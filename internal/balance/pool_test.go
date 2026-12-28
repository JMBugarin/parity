package balance

import (
	"context"
	"runtime"
	"testing"
	"time"
	"weak"
)

func pool(policy Policy, names ...string) *Pool {
	p := NewPool(Options{Policy: policy, Eject: time.Minute})
	var eps []Endpoint
	for _, n := range names {
		eps = append(eps, Endpoint{Name: n, URL: "http://" + n, Ready: true})
	}
	p.Update(eps)
	return p
}

func pick(t *testing.T, p *Pool, exclude ...string) string {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	l, err := p.Pick(ctx, exclude)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Release()
	return l.Name()
}

func TestPickAvoidsExcludedUnlessNothingElse(t *testing.T) {
	p := pool(RoundRobin, "a", "b")
	for i := 0; i < 10; i++ {
		if got := pick(t, p, "a"); got != "b" {
			t.Fatalf("picked excluded %s", got)
		}
	}
	if got := pick(t, p, "a", "b"); got != "a" && got != "b" {
		t.Fatal("no fallback")
	}
}

func TestLeastOutstanding(t *testing.T) {
	p := pool(LeastOutstanding, "a", "b", "c")
	ctx := context.Background()
	la, _ := p.Pick(ctx, []string{"b", "c"})
	lb, _ := p.Pick(ctx, []string{"a", "c"})
	if la.Name() != "a" || lb.Name() != "b" {
		t.Fatal("setup")
	}
	for i := 0; i < 5; i++ {
		if got := pick(t, p); got != "c" {
			t.Fatalf("least outstanding picked %s", got)
		}
	}
	la.Release()
	la.Release()
	if p.Get("a").Outstanding() != 0 {
		t.Fatal("double release counted twice")
	}
	lb.Release()
}

func TestEjectedReplicaIsLastResort(t *testing.T) {
	p := pool(RoundRobin, "a", "b")
	l, _ := p.Pick(context.Background(), []string{"b"})
	l.Fail("reset")
	l.Release()
	for i := 0; i < 6; i++ {
		if got := pick(t, p); got != "b" {
			t.Fatalf("ejected replica picked: %s", got)
		}
	}
	lb, _ := p.Pick(context.Background(), []string{"a"})
	lb.Fail("reset")
	lb.Release()
	if got := pick(t, p, "b"); got != "a" {
		t.Fatalf("both ejected, b excluded: want a, got %s", got)
	}
	p.SetHealthy(p.Get("a"), true)
	seen := map[string]bool{}
	for i := 0; i < 6; i++ {
		seen[pick(t, p)] = true
	}
	if !seen["a"] {
		t.Fatal("a healthy probe should end the ejection")
	}
}

func TestDrainOnTerminatingOrRemoved(t *testing.T) {
	p := pool(RoundRobin, "a", "b")
	a := p.Get("a")
	ch := a.Draining()
	p.Update([]Endpoint{{Name: "a", URL: "http://a", Ready: true, Terminating: true}, {Name: "b", URL: "http://b", Ready: true}})
	select {
	case <-ch:
	default:
		t.Fatal("terminating endpoint did not start draining")
	}
	for i := 0; i < 6; i++ {
		if got := pick(t, p); got != "b" {
			t.Fatalf("draining replica picked")
		}
	}
	bch := p.Get("b").Draining()
	p.Update([]Endpoint{{Name: "a", URL: "http://a", Ready: true, Terminating: true}})
	select {
	case <-bch:
	default:
		t.Fatal("removed endpoint did not start draining")
	}
}

func TestDrainOnReadinessLoss(t *testing.T) {
	p := pool(RoundRobin, "a")
	old := p.Get("a")
	p.Update([]Endpoint{{Name: "a", URL: "http://a"}})
	select {
	case <-old.Draining():
	default:
		t.Fatal("streams were not told that their replica is not ready")
	}
	p.Update([]Endpoint{{Name: "a", URL: "http://a", Ready: true}})
	if pick(t, p) != "a" {
		t.Fatal("a recovered replica gets no requests")
	}
	select {
	case <-p.Get("a").Draining():
		t.Fatal("a recovered replica is still draining")
	default:
	}
}

func TestPickWaitsForAReplica(t *testing.T) {
	p := NewPool(Options{})
	go func() {
		time.Sleep(50 * time.Millisecond)
		p.Update([]Endpoint{{Name: "late", URL: "http://late", Ready: true}})
	}()
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	l, err := p.Pick(ctx, nil)
	if err != nil || l.Name() != "late" {
		t.Fatalf("got %v", err)
	}
	l.Release()
	empty := NewPool(Options{})
	ctx2, cancel2 := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel2()
	if _, err := empty.Pick(ctx2, nil); err == nil {
		t.Fatal("empty pool returned a lease")
	}
}

func TestStallTimeoutFromGaps(t *testing.T) {
	p := NewPool(Options{Stall: StallConfig{Multiplier: 10, Min: 50 * time.Millisecond, Max: 2 * time.Second, Default: time.Second}})
	p.Update([]Endpoint{{Name: "a", URL: "http://a", Ready: true}})
	r := p.Get("a")
	if r.StallTimeout() != time.Second {
		t.Fatal("default before enough gaps")
	}
	for i := 0; i < 200; i++ {
		r.ObserveGap(20 * time.Millisecond)
	}
	if got := r.StallTimeout(); got != 200*time.Millisecond {
		t.Fatalf("10 × p99 of 20 ms = %s", got)
	}
	for i := 0; i < 600; i++ {
		r.ObserveGap(time.Second)
	}
	if got := r.StallTimeout(); got != 2*time.Second {
		t.Fatalf("clamped to max, got %s", got)
	}
}

func TestFirstStallTimeoutUsesEveryGap(t *testing.T) {
	r := pool(RoundRobin, "a").Get("a")
	r.ObserveGap(time.Millisecond)
	for range gapWarmup - 1 {
		r.ObserveGap(50 * time.Millisecond)
	}
	if got := r.StallTimeout(); got != 500*time.Millisecond {
		t.Fatalf("10 × p99 of 50 ms = %s", got)
	}
}

func TestHealthCheckerForgetsRetiredReplicas(t *testing.T) {
	p := pool(RoundRobin, "old")
	old := weak.Make(p.Get("old"))
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	(&HealthChecker{Pool: p, Interval: time.Millisecond, Probe: func(_ context.Context, url string) error {
		if url == "http://old" {
			p.Update([]Endpoint{{Name: "new", URL: "http://new", Ready: true}})
			return nil
		}
		runtime.GC()
		if old.Value() != nil {
			t.Error("the checker still holds a replica that is gone")
		}
		cancel()
		return nil
	}}).Run(ctx)
}

func TestParseStatic(t *testing.T) {
	eps, err := ParseStatic("a=http://x:1, http://y:2/")
	if err != nil || len(eps) != 2 || eps[0].Name != "a" || eps[1].URL != "http://y:2" {
		t.Fatalf("%v %+v", err, eps)
	}
	if _, err := ParseStatic(""); err == nil {
		t.Fatal("empty spec accepted")
	}
}
