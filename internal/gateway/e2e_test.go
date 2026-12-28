package gateway_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"go.uber.org/goleak"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/detsim"
	"github.com/JMBugarin/parity/internal/harness"
	"github.com/JMBugarin/parity/internal/splice"
)

func TestMain(m *testing.M) { goleak.VerifyTestMain(m) }

// mutated is set when a deliberate bug is on. See mutation_test.go.
var mutated bool

type call struct {
	content     string
	maxTokens   int
	temperature float64
	seed        int64
	stop        []string
	fault       string
	ignoreEOS   bool
	stream      bool
}

func post(t *testing.T, c *harness.Cluster, k call) *checker.Transcript {
	t.Helper()
	body := map[string]any{
		"model":            "detsim",
		"messages":         []map[string]string{{"role": "user", "content": k.content}},
		"max_tokens":       k.maxTokens,
		"temperature":      k.temperature,
		"stream":           k.stream,
		"stream_options":   map[string]bool{"include_usage": true},
		"return_token_ids": true,
		"ignore_eos":       k.ignoreEOS,
	}
	if !k.stream {
		delete(body, "stream_options")
	}
	if k.seed != 0 {
		body["seed"] = k.seed
	}
	if len(k.stop) > 0 {
		body["stop"] = k.stop
	}
	b, _ := json.Marshal(body)
	req, _ := http.NewRequest(http.MethodPost, c.GW.URL+"/v1/chat/completions", strings.NewReader(string(b)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Parity-Debug", "1")
	if k.fault != "" {
		req.Header.Set("X-Detsim-Fault", k.fault)
	}
	start := time.Now()
	resp, err := c.Client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	return checker.ReadIDs(resp, start)
}

func expected(c *harness.Cluster, k call) (*checker.Expected, []int) {
	e := c.Engines[0]
	prompt := e.Vocab.ChatPrompt([]detsim.Message{{Role: "user", Content: k.content}})
	sp := detsim.Sampling{Temperature: k.temperature, Seed: uint64(k.seed), HasSeed: k.seed != 0, IgnoreEOS: k.ignoreEOS}
	return checker.DetsimExpected(e.Model, prompt, k.maxTokens, sp, k.stop, false), prompt
}

func cluster(t *testing.T, change ...func(*harness.Options)) *harness.Cluster {
	o := harness.Options{
		Replicas: 2,
		Detsim:   detsim.Config{Seed: 11, EOSPeriod: 300},
		Splice:   splice.Config{MaxSplices: 2, MaxRetries: 2, VerifySplice: true, FirstTokenTimeout: 2 * time.Second, AbortTimeout: 200 * time.Millisecond, DrainGrace: 100 * time.Millisecond},
		Stall:    balance.StallConfig{Default: 150 * time.Millisecond, Min: 50 * time.Millisecond, Max: 300 * time.Millisecond, Multiplier: 10},
	}
	for _, f := range change {
		f(&o)
	}
	c := harness.Start(o)
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		if err := c.Idle(ctx); err != nil {
			t.Errorf("engines still generating after the test: %v", err)
		}
		for _, line := range metrics(c, "parity_continuity_violations_total{") {
			if !strings.HasSuffix(line, " 0") {
				t.Error(line)
			}
		}
		c.Close()
	})
	return c
}

func metrics(c *harness.Cluster, prefix string) []string {
	w := httptest.NewRecorder()
	c.Gateway.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	var out []string
	for line := range strings.Lines(w.Body.String()) {
		if strings.HasPrefix(line, prefix) {
			out = append(out, strings.TrimSpace(line))
		}
	}
	return out
}

func compare(t *testing.T, c *harness.Cluster, k call) (*checker.Transcript, []checker.Violation) {
	t.Helper()
	got := post(t, c, k)
	want, prompt := expected(c, k)
	decoded := checker.DetsimDecode(c.Engines[0].Vocab, prompt, got.IDs, k.stop, false)
	return got, checker.Check(got, want, decoded, false)
}

func checkAgainstReference(t *testing.T, c *harness.Cluster, k call) *checker.Transcript {
	t.Helper()
	got, vs := compare(t, c, k)
	if len(vs) > 0 {
		t.Fatalf("fault %q: %v\nnotes %v\nusage %+v", k.fault, vs, got.Notes, got.Usage)
	}
	return got
}

func TestUninterrupted(t *testing.T) {
	c := cluster(t)
	got := checkAgainstReference(t, c, call{content: "tell me about the fox", maxTokens: 200, stream: true, ignoreEOS: true})
	if got.Usage.Parity.Failovers != 0 || len(got.IDs) != 200 {
		t.Fatalf("usage %+v", got.Usage)
	}
}

func TestFailoverFaults(t *testing.T) {
	c := cluster(t)
	for _, fault := range []string{
		"1:die@137",
		"1:die@0",
		"1:5xx",
		"1:cut@50",
		"1:eof@64",
		"1:eof@42", // Inside a character.
		"1:err@10",
		"1:abort@99",
		"*:drip/1ms;1:abort@99",
		"1:stall@40/1s",
		"1:die@30;2:die@60",
		"1:holdback,eof@77",
		"*:chunk=3;1:die@41",
		"1:die@1",
		"1:die@199",
	} {
		t.Run(fault, func(t *testing.T) {
			got := checkAgainstReference(t, c, call{content: "a story about 🦊 and 日本", maxTokens: 200, stream: true, ignoreEOS: true, fault: fault})
			if strings.Contains(fault, "@0") || strings.Contains(fault, "5xx") {
				if got.Usage.Parity.Failovers != 0 {
					t.Fatalf("pre-token failure should be a retry: %+v", got.Usage.Parity)
				}
			} else if got.Usage.Parity.Failovers == 0 {
				t.Fatalf("expected a failover, usage %+v", got.Usage.Parity)
			}
		})
	}
}

// TestFailureAtEveryPosition ends the first attempt after each token in turn.
// Some of these positions are inside a character.
func TestFailureAtEveryPosition(t *testing.T) {
	const tokens = 200
	for _, fault := range []string{"1:eof@%d", "1:abort@%d", "*:chunk=3;1:eof@%d", "*:holdback;1:eof@%d", "*:holdback,chunk=3;1:abort@%d"} {
		for _, fixed := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s fixed=%v", fault, fixed), func(t *testing.T) {
				t.Parallel()
				c := cluster(t, func(o *harness.Options) {
					o.Detsim.FixedDetok = fixed
					o.Stall = balance.StallConfig{Min: 2 * time.Second}
				})
				for at := range tokens {
					checkAgainstReference(t, c, call{content: "a story about 🦊 and 日本", maxTokens: tokens, stream: true, ignoreEOS: true, fault: fmt.Sprintf(fault, at)})
				}
			})
		}
	}
}

func TestStopStringAcrossSplice(t *testing.T) {
	c := cluster(t)
	base := call{content: "stop strings", maxTokens: 120, stream: true, ignoreEOS: true}
	ref, _ := expected(c, base)
	// A TCP reset may discard queued bytes. Use an orderly early EOF here
	// so the chosen stop string really crosses the observed boundary.
	var stop string
	var boundary int
	var pieces []string
	ds := detsim.NewDecodeStream(c.Engines[0].Vocab, c.Engines[0].Vocab.ChatPrompt([]detsim.Message{{Role: "user", Content: base.content}}), true, false)
	for _, id := range ref.IDs {
		pieces = append(pieces, ds.Step(id))
	}
	for i := 30; i < len(pieces)-1 && stop == ""; i++ {
		left, right := []rune(pieces[i]), []rune(pieces[i+1])
		if len(left) >= 2 && len(right) >= 2 {
			candidate := string(left[len(left)-2:]) + string(right[:2])
			if strings.Count(strings.Join(pieces, ""), candidate) == 1 {
				stop, boundary = candidate, i+1
			}
		}
	}
	if stop == "" {
		t.Fatal("no unique cross-token stop string")
	}
	base.stop = []string{stop}
	base.fault = fmt.Sprintf("1:eof@%d", boundary)
	got := checkAgainstReference(t, c, base)
	if len(got.Notes) != 1 || !strings.HasSuffix(got.Notes[0], fmt.Sprintf(" at=%d", boundary)) {
		t.Fatalf("wrong splice boundary: %v", got.Notes)
	}
	if got.Finish != "stop" || got.StopReason != stop {
		t.Fatalf("finish %q stop_reason %v", got.Finish, got.StopReason)
	}
}

func TestSampledContinuity(t *testing.T) {
	c := cluster(t)
	k := call{content: "sampled", maxTokens: 150, temperature: 0.8, seed: 99, stream: true, ignoreEOS: true, fault: "1:die@60"}
	got := post(t, c, k)
	_, prompt := expected(c, k)
	decoded := checker.DetsimDecode(c.Engines[0].Vocab, prompt, got.IDs, nil, false)
	if vs := checker.Check(got, nil, decoded, false); len(vs) > 0 {
		t.Fatal(vs)
	}
	sp := detsim.Sampling{Temperature: 0.8, Seed: 99, HasSeed: true, IgnoreEOS: true}
	if v := checker.DetsimSampled(c.Engines[0].Model, prompt, got, sp); v != nil {
		t.Fatal(v)
	}
}

func TestNonStreaming(t *testing.T) {
	c := cluster(t)
	checkAgainstReference(t, c, call{content: "no stream", maxTokens: 80, ignoreEOS: true, fault: "1:die@20"})
}

func TestClientCancelAbortsUpstream(t *testing.T) {
	c := cluster(t)
	body := `{"model":"detsim","messages":[{"role":"user","content":"cancel me"}],"max_tokens":5000,"stream":true,"ignore_eos":true}`
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, c.GW.URL+"/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("X-Detsim-Fault", "*:drip/2ms;1:die@20")
	resp, err := c.Client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 4096)
	n := 0
	for n < 2000 {
		m, err := resp.Body.Read(buf)
		n += m
		if err != nil {
			break
		}
	}
	cancel()
	resp.Body.Close()
	ictx, icancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer icancel()
	if err := c.Idle(ictx); err != nil {
		t.Fatalf("upstream generation kept running after the client left: %v", err)
	}
	const want = `parity_requests_total{code="499",outcome="client_cancel"} 1`
	for end := time.Now().Add(2 * time.Second); !slices.Contains(metrics(c, "parity_requests_total"), want); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("got %q", metrics(c, "parity_requests_total"))
		}
	}
}

// TestReplicaDrain retires one replica while streams run on it. Every stream
// must finish unchanged, and the ones on that replica must move after the drain
// grace.
func TestReplicaDrain(t *testing.T) {
	t.Run("terminating", func(t *testing.T) { drain(t, balance.Endpoint{Ready: true, Terminating: true}) })
	t.Run("not ready", func(t *testing.T) { drain(t, balance.Endpoint{}) })
}

func drain(t *testing.T, state balance.Endpoint) {
	c := cluster(t)
	const n = 8
	type out struct {
		k   call
		got *checker.Transcript
	}
	results := make(chan out, n)
	for i := 0; i < n; i++ {
		k := call{content: "drain " + string(rune('a'+i)), maxTokens: 150, stream: true, ignoreEOS: true, fault: "*:drip/3ms"}
		go func() { results <- out{k, post(t, c, k)} }()
	}
	time.Sleep(100 * time.Millisecond)
	var eps []balance.Endpoint
	for i, s := range c.Servers {
		e := balance.Endpoint{Ready: true}
		if i == 0 {
			e = state
		}
		e.Name, e.URL = "engine-"+string(rune('a'+i)), s.URL
		eps = append(eps, e)
	}
	c.Pool.Update(eps)
	drained := 0
	for i := 0; i < n; i++ {
		r := <-results
		want, prompt := expected(c, r.k)
		decoded := checker.DetsimDecode(c.Engines[0].Vocab, prompt, r.got.IDs, nil, false)
		if vs := checker.Check(r.got, want, decoded, false); len(vs) > 0 {
			t.Fatalf("%s: %v", r.k.content, vs)
		}
		for _, a := range r.got.Usage.Parity.Attempts {
			if a.End == "drain" {
				drained++
			}
		}
	}
	if drained == 0 {
		t.Fatal("no stream moved off the draining replica")
	}
}

// TestDrainWithNowhereToGo drains the only replica. Leaving it would end the
// stream, so it stays.
func TestDrainWithNowhereToGo(t *testing.T) {
	c := cluster(t, func(o *harness.Options) { o.Replicas = 1 })
	k := call{content: "last one", maxTokens: 150, stream: true, ignoreEOS: true, fault: "*:drip/3ms"}
	time.AfterFunc(50*time.Millisecond, func() {
		c.Pool.Update([]balance.Endpoint{{Name: "engine-a", URL: c.Servers[0].URL, Ready: true, Terminating: true}})
	})
	got := checkAgainstReference(t, c, k)
	if n := len(got.Usage.Parity.Attempts); n != 1 {
		t.Fatalf("%d attempts", n)
	}
}

func TestGatewayDrainKeepsServing(t *testing.T) {
	c := cluster(t)
	resp, err := c.Client.Get(c.GW.URL + "/ready")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("ready before drain: %v", err)
	}
	resp.Body.Close()
	c.Gateway.StartDrain()
	resp, _ = c.Client.Get(c.GW.URL + "/ready")
	resp.Body.Close()
	if resp.StatusCode != 503 {
		t.Fatalf("ready while draining: %d", resp.StatusCode)
	}
	checkAgainstReference(t, c, call{content: "after drain", maxTokens: 40, stream: true, ignoreEOS: true})
}
