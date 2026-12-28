//go:build parity_live

package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/upstream"
)

type cuts struct {
	*obs.Metrics
	splices, retries, midChar int
}

func (c *cuts) Resume(gap time.Duration, reprefill int) {
	c.splices++
	c.Metrics.Resume(gap, reprefill)
}
func (c *cuts) Retry(reason string) { c.retries++; c.Metrics.Retry(reason) }
func (c *cuts) Reconciled(kind string) {
	if kind == "mid_char" {
		c.midChar++
	}
	c.Metrics.Reconciled(kind)
}

// TestLiveVLLM cuts greedy answers of a running vLLM after every event and
// compares them with the answer its own chat endpoint streams without a cut.
// docs/evidence/M1 has the commands.
func TestLiveVLLM(t *testing.T) {
	base := os.Getenv("PARITY_LIVE")
	pool := balance.NewPool(balance.Options{Stall: balance.StallConfig{Min: 20 * time.Second, Max: time.Minute}})
	pool.Update([]balance.Endpoint{{Name: "a", URL: base, Ready: true}, {Name: "b", URL: base, Ready: true}})
	conns := upstream.NewTransport(upstream.Options{})
	up := upstream.New(upstream.Options{Transport: &upstream.FaultTransport{Base: conns}, CallTimeout: time.Minute})
	m := obs.NewMetrics()
	seen := &cuts{Metrics: m}
	engine := splice.NewEngine(splice.Config{MaxSplices: 2, MaxRetries: 2, VerifySplice: true, FirstTokenTimeout: 2 * time.Minute}, up, pool, seen, nil)
	defer func() { engine.Wait(); conns.CloseIdleConnections(); http.DefaultClient.CloseIdleConnections() }()
	g := New(Config{ForwardPrefixes: []string{"X-Parity-Fault"}}, engine, pool, up, m, nil, nil)

	type obj = map[string]any
	type liveCase struct {
		name, prompt string
		extra        obj
	}
	const (
		chars  = "Reply with only these characters: 🪐🧬🫠🪐🦤🫨🪿🧬" // two or three tokens each in Qwen3
		mixed  = "Copy this line exactly: a🪐b🧬c🫠d🫠🫠e🦤f"
		count  = "Count from 1 to 25. Write only the numbers, separated by a comma and a space."
		person = "Give me a person as JSON."
	)
	cases := []liveCase{
		{"1 token per event", chars, nil},
		{"2 tokens per event", chars, obj{"stream_interval": 2}},
		{"3 tokens per event", chars, obj{"stream_interval": 3}},
		{"5 tokens per event", chars, obj{"stream_interval": 5}},
		{"special tokens kept", chars, obj{"stream_interval": 3, "skip_special_tokens": false}},
		{"letters between", mixed, obj{"stream_interval": 2}},
		{"stop strings with emoji", mixed, obj{"stop": []string{"🫠e", "🦤"}}},
		{"stop string", count, obj{"stop": []string{"7,8", "17"}}},
		{"stop strings that overlap", count, obj{"stop": []string{"5,6,7", "6", ",6"}}},
		{"stop string after min_tokens", count, obj{"min_tokens": 21, "stop": []string{"3", "1,2"}}},
		{"stop string kept", count, obj{"stop": []string{"9,1"}, "include_stop_str_in_output": true}},
		{"stop token", count, obj{"stop_token_ids": []int{24}}},
		{"stop token kept", count, obj{"stop_token_ids": []int{24}, "include_stop_str_in_output": true}},
	}
	for n := 1; n < 22; n++ {
		cases = append(cases, liveCase{fmt.Sprintf("max_tokens %d", n), chars, obj{"max_tokens": n, "stream_interval": 3}})
	}

	// An empty fault asks vLLM itself.
	send := func(c liveCase, fault string) *checker.Transcript {
		body := obj{"model": "qwen3-0.6b", "messages": []obj{{"role": "user", "content": c.prompt}}, "max_tokens": 60, "temperature": 0,
			"stream": true, "return_token_ids": true, "stream_options": obj{"include_usage": true}, "chat_template_kwargs": obj{"enable_thinking": false}}
		maps.Copy(body, c.extra)
		b, _ := json.Marshal(body)
		if fault == "" {
			resp, err := http.Post(base+chatPath, "application/json", bytes.NewReader(b))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			return checker.Read(resp, time.Now())
		}
		r := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(b))
		r.Header.Set("X-Parity-Fault", fault)
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		return checker.Read(w.Result(), time.Now())
	}

	streams := 0
	for _, c := range cases {
		want := send(c, "")
		if want.Error != "" || want.Finish == "" || want.Usage == nil {
			t.Fatalf("%s: vLLM's own answer failed: %+v", c.name, want)
		}
		every, _ := c.extra["stream_interval"].(int)
		faults := []string{"none"}
		for k := range len(want.IDs)/max(1, every) + 1 {
			faults = append(faults, fmt.Sprintf("1:die@%d", k), fmt.Sprintf("1:die@%d;2:die@%d", k, 1+k%3))
		}
		for _, fault := range faults {
			got := send(c, fault)
			if !slices.Equal(got.IDs, want.IDs) || got.Text != want.Text || got.Finish != want.Finish ||
				fmt.Sprint(got.StopReason) != fmt.Sprint(want.StopReason) || got.Error != "" || got.Usage == nil ||
				got.Usage.PromptTokens != want.Usage.PromptTokens || got.Usage.CompletionTokens != want.Usage.CompletionTokens {
				t.Errorf("%s, %s:\n got %q %v, finish %q %v, error %q\nwant %q %v, finish %q %v", c.name, fault,
					got.Text, got.IDs, got.Finish, got.StopReason, got.Error, want.Text, want.IDs, want.Finish, want.StopReason)
			}
		}
		streams += len(faults)
		t.Logf("%-28s %3d tokens, %3d streams: %q, %s", c.name, len(want.IDs), len(faults), want.Text, want.Finish)
	}
	t.Logf("%d streams, %d retries, %d splices, %d of them inside a character", streams, seen.retries, seen.splices, seen.midChar)

	// vLLM starts a grammar again for every request, so a cut document must end with an error.
	doc := liveCase{"json", person, obj{"response_format": obj{"type": "json_schema", "json_schema": obj{"name": "person", "schema": obj{
		"type": "object", "required": []string{"name", "age"}, "properties": obj{"name": obj{"type": "string"}, "age": obj{"type": "integer"}}}}}}}
	want := send(doc, "")
	for _, fault := range []string{"none", "1:die@0", "1:die@1", "1:die@9"} {
		got := send(doc, fault)
		cut := fault == "1:die@1" || fault == "1:die@9"
		if !strings.HasPrefix(want.Text, got.Text) || (got.Error != "") != cut || !cut && got.Text != want.Text {
			t.Errorf("json, %s: got %q, error %q, want %q", fault, got.Text, got.Error, want.Text)
		}
		t.Logf("json, %-8s %q, error %q", fault, got.Text, got.Error)
	}
}
