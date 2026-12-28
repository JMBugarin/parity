//go:build parity_live

package gateway

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/sse"
	"github.com/JMBugarin/parity/internal/upstream"
)

// One request runs at a time. A reader may still be draining its last
// response when the next request starts, so each body owns its capture.
type capture struct {
	http.RoundTripper
	bodies []*wire
}

type wire struct {
	io.ReadCloser
	mu    sync.Mutex
	data  bytes.Buffer
	reset bool
}

func (c *capture) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := c.RoundTripper.RoundTrip(r)
	if err == nil && strings.HasSuffix(r.URL.Path, "/generate") {
		b := &wire{ReadCloser: resp.Body}
		resp.Body = b
		c.bodies = append(c.bodies, b)
	}
	return resp, err
}

func (b *wire) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.data.Write(p[:n])
	b.reset = b.reset || errors.Is(err, syscall.ECONNRESET)
	return n, err
}

// Count only through the token that ended the client answer. A local
// stop string can leave additional upstream events in the read buffer.
func (b *wire) events(tokens int) (int, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	rd := sse.NewReader(bytes.NewReader(b.data.Bytes()), 0)
	n := 0
	for tokens > 0 {
		ev, err := rd.Next()
		if err != nil {
			break
		}
		var ch upstream.Chunk
		if json.Unmarshal(ev.Data, &ch) != nil {
			break
		}
		n++
		if len(ch.Choices) > 0 {
			tokens -= len(ch.Choices[0].TokenIDs)
		}
	}
	return n, b.reset
}

type cuts struct {
	*obs.Metrics
	replicas []string
	inside   []bool
}

func (c *cuts) Attempt(replica string) {
	c.replicas = append(c.replicas, replica)
	c.inside = append(c.inside, false)
	c.Metrics.Attempt(replica)
}

func (c *cuts) Reconciled(kind string) {
	if kind == "mid_char" {
		c.inside[len(c.inside)-1] = true
	}
	c.Metrics.Reconciled(kind)
}

type liveAttempt struct {
	checker.Attempt
	Inside bool `json:"inside_character"`
	Events int  `json:"events"`
	Reset  bool `json:"reset"`
}

type streamRecord struct {
	Case     string              `json:"case"`
	Plan     string              `json:"plan"`
	Result   string              `json:"result"`
	Attempts []liveAttempt       `json:"attempts"`
	Answer   *checker.Transcript `json:"answer"`
}

func checkLive(got, want *checker.Transcript, cut bool) error {
	if cut {
		if got.Status != 200 || !got.Done || len(got.Malformed) > 0 || got.Finish != "" || got.Usage != nil ||
			got.Error != "a structured output cannot continue on another replica: upstream reset: connection reset by peer" ||
			got.Text == "" || got.Text == want.Text || !strings.HasPrefix(want.Text, got.Text) ||
			len(got.IDs) == 0 || len(got.IDs) >= len(want.IDs) || !slices.Equal(got.IDs, want.IDs[:len(got.IDs)]) {
			return fmt.Errorf("invalid structured interruption: %+v", got)
		}
		return nil
	}
	switch v := got.StopReason.(type) {
	case nil, string:
	case float64:
		if v < 0 || v != float64(int64(v)) {
			return fmt.Errorf("invalid stop token %v", v)
		}
	default:
		return fmt.Errorf("invalid stop reason %#v", v)
	}
	var expected *checker.Expected
	if want != nil {
		expected = &checker.Expected{IDs: want.IDs, Text: want.Text, Finish: want.Finish, PromptTokens: want.Usage.PromptTokens}
		if !reflect.DeepEqual(got.StopReason, want.StopReason) {
			return fmt.Errorf("stop reason %#v, want %#v", got.StopReason, want.StopReason)
		}
	}
	if vs := checker.Check(got, expected, "", true); len(vs) > 0 {
		return fmt.Errorf("%v", vs)
	}
	u := got.Usage
	if u == nil || u.PromptTokens <= 0 || u.TotalTokens != u.PromptTokens+len(got.IDs) || len(got.IDs) == 0 {
		return fmt.Errorf("invalid usage %+v", u)
	}
	return nil
}

func (r *streamRecord) inspect(seen *cuts, bodies []*wire, plan []int, cut bool) error {
	got := r.Answer
	var attempts []checker.Attempt
	if cut && len(seen.replicas) == 1 {
		// Error streams have no usage frame. The sole attempt owns every ID.
		attempts = []checker.Attempt{{N: 1, Replica: seen.replicas[0], Tokens: len(got.IDs), End: "reset"}}
	} else if got.Usage != nil && got.Usage.Parity != nil {
		attempts = got.Usage.Parity.Attempts
	}
	if len(attempts) == 0 || len(attempts) != len(seen.replicas) || len(attempts) != len(bodies) {
		return fmt.Errorf("attempts %v, dispatched %v, bodies %d", attempts, seen.replicas, len(bodies))
	}
	// A reset before the first token can precede the verification
	// callback. The next attempt then verifies the same resume point.
	for i := len(attempts) - 2; i > 0; i-- {
		if attempts[i].Tokens == 0 {
			seen.inside[i] = seen.inside[i+1]
		}
	}
	start, reprefill, splices := 0, 0, 0
	for i, a := range attempts {
		events, reset := bodies[i].events(len(got.IDs) - start)
		r.Attempts = append(r.Attempts, liveAttempt{a, seen.inside[i], events, reset})
		expected := 0
		if i > 0 {
			expected = got.Usage.PromptTokens + start
			if start > 0 {
				splices++
			}
		}
		if a.N != i+1 || a.StartAt != start || a.Tokens < 0 || a.Reprefill != expected || a.Replica != seen.replicas[i] {
			return fmt.Errorf("invalid attempt %+v", a)
		}
		if i < len(plan) {
			if !reset || events != plan[i] || a.End != "reset" {
				return fmt.Errorf("missed reset %d after %d events", i+1, plan[i])
			}
		} else if reset || a.End != got.Finish && !(got.Finish == "stop" && a.End == "stop_string") {
			return fmt.Errorf("unexpected end %+v", a)
		}
		start += a.Tokens
		reprefill += expected
	}
	if len(attempts) != len(plan)+1 && !cut || cut && len(attempts) != len(plan) || start != len(got.IDs) {
		return errors.New("plan or token count mismatch")
	}
	if !cut {
		p := got.Usage.Parity
		if p.Failovers != splices || p.ReprefillTokens != reprefill {
			return fmt.Errorf("invalid parity usage %+v", p)
		}
	}
	return nil
}

// TestLiveVLLM cuts greedy answers of a running vLLM after every event and
// compares them with the answer its own chat endpoint streams without a cut.
// docs/evidence/M1 has the commands.
func TestLiveVLLM(t *testing.T) {
	base := os.Getenv("PARITY_LIVE")
	if base == "" {
		t.Fatal("set PARITY_LIVE to the running vLLM URL")
	}
	pool := balance.NewPool(balance.Options{Stall: balance.StallConfig{Min: 20 * time.Second, Max: time.Minute}})
	pool.Update([]balance.Endpoint{{Name: "a", URL: base, Ready: true}, {Name: "b", URL: base, Ready: true}})
	conns := upstream.NewTransport(upstream.Options{})
	tr := &capture{RoundTripper: &upstream.FaultTransport{Base: conns}}
	up := upstream.New(upstream.Options{Transport: tr, CallTimeout: time.Minute})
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
	const specialPrompt = "Copy this line exactly: a🪐<|im_start|>b🧬c<|im_start|>🫠d🫠<|im_start|>🫠e"
	for i, interval := range []int{1, 2, 3, 3} {
		extra := obj{"logit_bias": obj{"151644": 9}, "stream_interval": interval}
		name := fmt.Sprintf("embedded specials interval %d", interval)
		if i == 3 {
			extra["skip_special_tokens"] = false
			name += " kept"
		}
		cases = append(cases, liveCase{name, specialPrompt, extra})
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
			return readLive(resp)
		}
		r := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(b))
		r.Header.Set("X-Parity-Fault", fault)
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		return readLive(w.Result())
	}

	f, err := os.Create("../../docs/evidence/M1/streams.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}()
	enc := json.NewEncoder(f)
	record := func(r streamRecord, err error) {
		if err != nil {
			r.Result = err.Error()
		}
		if err := enc.Encode(r); err != nil {
			t.Fatal(err)
		}
		if err != nil {
			t.Fatalf("%s %s: %v", r.Case, r.Plan, err)
		}
	}
	doc := liveCase{"json", person, obj{"response_format": obj{"type": "json_schema", "json_schema": obj{"name": "person", "schema": obj{
		"type": "object", "required": []string{"name", "age"}, "properties": obj{"name": obj{"type": "string"}, "age": obj{"type": "integer"}}}}}}}
	for _, c := range append(cases, doc) {
		want := send(c, "")
		err := checkLive(want, nil, false)
		if c.prompt == specialPrompt && !slices.Contains(want.IDs, 151644) {
			err = errors.Join(err, errors.New("reference never produced special token 151644"))
		}
		record(streamRecord{Case: c.name, Plan: "reference", Result: "ok", Answer: want}, err)
		run := func(plan ...int) int {
			fault := "none"
			if len(plan) > 0 {
				fault = fmt.Sprintf("1:die@%d", plan[0])
			}
			if len(plan) > 1 {
				fault += fmt.Sprintf(";2:die@%d", plan[1])
			}
			seen.replicas, seen.inside, tr.bodies = nil, nil, nil
			got := send(c, fault)
			cut := c.name == "json" && len(plan) > 0 && plan[0] > 0
			r := streamRecord{Case: c.name, Plan: fault, Result: "ok", Answer: got}
			if cut {
				r.Result = "structured interruption"
			}
			err := r.inspect(seen, tr.bodies, plan, cut)
			record(r, errors.Join(err, checkLive(got, want, cut)))
			return r.Attempts[len(r.Attempts)-1].Events
		}
		events := run()
		if events == 0 {
			t.Fatal("empty generate stream")
		}
		if c.name == "json" {
			run(0)
			run(1)
			run(9)
			continue
		}
		for k := range events {
			remaining := run(k)
			if remaining == 0 {
				t.Fatal("empty resumed generate stream")
			}
			// Even a last, text-free stop token can be interrupted at zero.
			run(k, min(1+k%3, remaining-1))
		}
	}
}

// The general checker also accepts multi-choice chat. A live comparison
// expects a single choice, followed by a separate usage frame on success.
func readLive(resp *http.Response) *checker.Transcript {
	var raw bytes.Buffer
	copyResp := *resp
	copyResp.Body = io.NopCloser(io.TeeReader(resp.Body, &raw))
	x := checker.ReadIDs(&copyResp, time.Now())
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		x.Malformed = append(x.Malformed, "expected SSE")
		return x
	}
	rd := sse.NewReader(&raw, 0)
	finished, terminal := false, false
	for {
		ev, err := rd.Next()
		if err != nil || string(ev.Data) == "[DONE]" {
			break
		}
		var frame struct {
			Choices []struct {
				Index  *int           `json:"index"`
				Finish *string        `json:"finish_reason"`
				Delta  map[string]any `json:"delta"`
			} `json:"choices"`
			Error any            `json:"error"`
			Usage *checker.Usage `json:"usage"`
		}
		if json.Unmarshal(ev.Data, &frame) != nil {
			x.Malformed = append(x.Malformed, "invalid chat frame")
			continue
		}
		switch {
		case terminal:
			x.Malformed = append(x.Malformed, "data after usage or error")
		case frame.Error != nil && !finished && frame.Usage == nil && len(frame.Choices) == 0:
			terminal = true
		case frame.Usage != nil && finished && len(frame.Choices) == 0:
			terminal = true
		case !finished && len(frame.Choices) == 1 && frame.Usage == nil && frame.Error == nil:
			c := frame.Choices[0]
			if c.Index == nil || *c.Index != 0 || c.Delta == nil || c.Finish != nil && *c.Finish == "" {
				x.Malformed = append(x.Malformed, "invalid choice")
			}
			finished = c.Finish != nil
		default:
			x.Malformed = append(x.Malformed, "unexpected chat frame")
		}
	}
	return x
}

func TestLiveFrames(t *testing.T) {
	const finish = `data: {"choices":[{"index":0,"delta":{"content":"a"},"token_ids":[1],"finish_reason":"length"}]}` + "\n\n"
	const usage = `data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}` + "\n\n"
	const done = "data: [DONE]\n\n"
	for i, body := range []string{
		finish + usage + done,
		"data: {}\n\n" + finish + usage + done,
		finish + usage + usage + done,
		finish + finish + usage + done,
		finish + usage + done + done,
		strings.Replace(finish, `"index":0`, `"index":1`, 1) + usage + done,
	} {
		w := httptest.NewRecorder()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, body)
		if err := checkLive(readLive(w.Result()), nil, false); (err == nil) != (i == 0) {
			t.Errorf("case %d: %v", i, err)
		}
	}
}

func TestExtraCount(t *testing.T) {
	g := serve(t, Config{}, splice.Config{}, replica{rendered: upTo(3), generate: func(w http.ResponseWriter, r *http.Request) {
		if firstAttempt(r) {
			sendChunk(w, []int{2}, "a", "")
			return
		}
		sendChunk(w, []int{3}, "", "stop")
	}, derender: func([]int) (string, bool) { return "a", false }})
	seen := &cuts{Metrics: g.metrics}
	g.engine = splice.NewEngine(splice.Config{MaxSplices: 1, VerifySplice: true}, g.up, g.pool, seen, nil)
	defer g.engine.Wait()
	x := ask(g)
	if err := checkLive(x, nil, false); err != nil {
		t.Fatal(err)
	}
	if len(seen.replicas) != 2 || x.Usage.Parity.Failovers != 1 || x.Usage.Parity.Attempts[1].StartAt != 1 || x.Text != "a" {
		t.Fatalf("missed splice: %+v", x.Usage.Parity)
	}
}

func TestLiveChecks(t *testing.T) {
	want := &checker.Transcript{Status: 200, IDsRequested: true, Text: "ab", IDs: []int{1, 2}, Finish: "stop", StopReason: float64(7), Done: true, Usage: &checker.Usage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3}}
	if err := checkLive(want, nil, false); err != nil {
		t.Fatal(err)
	}
	for i, change := range []func(*checker.Transcript){
		func(x *checker.Transcript) { x.Status = 502 }, func(x *checker.Transcript) { x.Done = false },
		func(x *checker.Transcript) { x.Malformed = []string{"two finish reasons"} }, func(x *checker.Transcript) { x.StopReason = "7" },
		func(x *checker.Transcript) { x.Usage.TotalTokens++ }, func(x *checker.Transcript) { x.Usage.PromptTokens++; x.Usage.TotalTokens++ },
		func(x *checker.Transcript) { x.Usage.CompletionTokens++ }, func(x *checker.Transcript) { x.Error = "failed" },
	} {
		x, u := *want, *want.Usage
		x.Usage = &u
		change(&x)
		if checkLive(&x, want, false) == nil {
			t.Errorf("accepted change %d", i)
		}
	}
	partial := &checker.Transcript{Status: 200, Done: true, Text: "a", IDs: []int{1}, Error: "a structured output cannot continue on another replica: upstream reset: connection reset by peer"}
	if err := checkLive(partial, want, true); err != nil {
		t.Fatal(err)
	}
	partial.Text = ""
	if checkLive(partial, want, true) == nil {
		t.Error("accepted empty prefix")
	}
	partial.Text, partial.Error = "a", "other"
	if checkLive(partial, want, true) == nil {
		t.Error("accepted unrelated failure")
	}

	bodies := []*wire{{reset: true}, {}}
	for i, b := range bodies {
		fmt.Fprintf(&b.data, "data: {\"choices\":[{\"token_ids\":[%d]}]}\n\n", i+1)
	}
	seen := &cuts{replicas: []string{"a", "b"}, inside: []bool{false, true}}
	want.Usage.Parity = &checker.Parity{Failovers: 1, ReprefillTokens: 2, Attempts: []checker.Attempt{
		{N: 1, Replica: "a", Tokens: 1, End: "reset"}, {N: 2, Replica: "b", StartAt: 1, Tokens: 1, Reprefill: 2, End: "stop"},
	}}
	r := streamRecord{Answer: want}
	if err := r.inspect(seen, bodies, []int{1}, false); err != nil || !r.Attempts[1].Inside {
		t.Fatal(err)
	}
	bodies[0].reset = false
	if r.inspect(seen, bodies, []int{1}, false) == nil {
		t.Error("missed reset")
	}
	bodies[0].reset = true
	if r.inspect(seen, bodies, []int{2}, false) == nil {
		t.Error("wrong event count")
	}
	want.Usage.Parity.ReprefillTokens++
	if r.inspect(seen, bodies, []int{1}, false) == nil {
		t.Error("wrong reprefill")
	}
}

func TestLiveResetEvidence(t *testing.T) {
	e := replica{rendered: upTo(2), generate: func(w http.ResponseWriter, r *http.Request) {
		if firstAttempt(r) {
			sendChunk(w, []int{2}, "a", "")
		}
		sendChunk(w, []int{3}, "", "stop")
	}, derender: func([]int) (string, bool) { return "a", false }}
	tr := &capture{RoundTripper: &upstream.FaultTransport{Base: inMemory{e}}}
	up := upstream.New(upstream.Options{Transport: tr})
	pool := balance.NewPool(balance.Options{})
	pool.Update([]balance.Endpoint{{Name: "a", URL: "http://a", Ready: true}})
	seen := &cuts{Metrics: obs.NewMetrics()}
	engine := splice.NewEngine(splice.Config{MaxSplices: 1, VerifySplice: true}, up, pool, seen, nil)
	defer engine.Wait()
	g := New(Config{ForwardPrefixes: []string{"X-Parity-Fault"}}, engine, pool, up, seen.Metrics, nil, nil)
	r := streamRecord{Answer: ask(g, "X-Parity-Fault", "1:die@1")}
	if err := r.inspect(seen, tr.bodies, []int{1}, false); err != nil {
		t.Fatal(err, r.Answer)
	}
	if r.Attempts[1].Events != 1 || r.Attempts[1].StartAt != 1 {
		t.Fatal(r.Attempts)
	}
}
