// Package balance tracks replicas (readiness, draining, load, inter-token
// latency) and picks one per attempt.
package balance

import (
	"context"
	"errors"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/JMBugarin/parity/internal/splice"
)

// Policy chooses among eligible replicas.
type Policy string

const (
	RoundRobin       Policy = "round-robin"
	LeastOutstanding Policy = "least-outstanding"
)

// Endpoint is a replica as discovery reports it.
type Endpoint struct {
	Name string
	URL  string
	// Ready is false for endpoints that should get no new requests.
	Ready bool
	// Terminating marks an endpoint that is shutting down: in-flight
	// streams get DrainGrace, then move.
	Terminating bool
}

// Replica is one engine instance.
type Replica struct {
	name, url string

	ready       atomic.Bool
	healthy     atomic.Bool
	outstanding atomic.Int64
	ejectUntil  atomic.Int64
	fails       atomic.Int64

	mu       sync.Mutex
	drainCh  chan struct{}
	draining bool
	gaps     []time.Duration
	gapPos   int
	gapN     int
	p99      time.Duration
	sinceP99 int

	stall StallConfig
}

// StallConfig turns observed inter-token gaps into a stall timeout:
// Multiplier × p99, clamped to [Min, Max].
type StallConfig struct {
	Multiplier float64
	Min, Max   time.Duration
	// Default applies until enough gaps have been seen.
	Default time.Duration
}

const (
	gapWindow = 512
	// gapWarmup is how many gaps give the first p99, and how many more pass
	// before each new one.
	gapWarmup = 32
)

func newReplica(e Endpoint, sc StallConfig) *Replica {
	r := &Replica{name: e.Name, url: e.URL, drainCh: make(chan struct{}), gaps: make([]time.Duration, gapWindow), stall: sc}
	r.ready.Store(e.Ready)
	r.healthy.Store(true)
	return r
}

func (r *Replica) Name() string { return r.name }
func (r *Replica) URL() string  { return r.url }

func (r *Replica) Outstanding() int64 { return r.outstanding.Load() }

func (r *Replica) Draining() <-chan struct{} {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.drainCh
}

func (r *Replica) isDraining() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.draining
}

func (r *Replica) startDrain() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if !r.draining {
		r.draining = true
		close(r.drainCh)
	}
}

func (r *Replica) ObserveGap(d time.Duration) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.gaps[r.gapPos] = d
	r.gapPos = (r.gapPos + 1) % gapWindow
	if r.gapN < gapWindow {
		r.gapN++
	}
	r.sinceP99++
	if r.sinceP99 >= gapWarmup {
		r.sinceP99 = 0
		w := slices.Clone(r.gaps[:r.gapN])
		sort.Slice(w, func(i, j int) bool { return w[i] < w[j] })
		r.p99 = w[(len(w)*99)/100]
	}
}

// StallTimeout is Multiplier × the replica's inter-token p99, clamped.
func (r *Replica) StallTimeout() time.Duration {
	r.mu.Lock()
	p99, n := r.p99, r.gapN
	r.mu.Unlock()
	if n < gapWarmup {
		return r.stall.Default
	}
	d := time.Duration(float64(p99) * r.stall.Multiplier)
	return min(max(d, r.stall.Min), r.stall.Max)
}

// Eligible reports whether new attempts may go to the replica.
func (r *Replica) Eligible(now time.Time) bool {
	return r.ready.Load() && r.healthy.Load() && !r.isDraining() && now.UnixNano() >= r.ejectUntil.Load()
}

// Pool is the replica set.
type Pool struct {
	policy Policy
	stall  StallConfig
	eject  time.Duration

	mu       sync.RWMutex
	replicas []*Replica
	byName   map[string]*Replica
	rr       atomic.Uint64
	changed  chan struct{}
}

type Options struct {
	Policy Policy
	Stall  StallConfig
	// Eject keeps a replica out of new picks after a connection-level
	// failure, until a health probe succeeds or this long passes.
	Eject time.Duration
}

func NewPool(o Options) *Pool {
	if o.Policy == "" {
		o.Policy = LeastOutstanding
	}
	if o.Stall.Multiplier == 0 {
		o.Stall.Multiplier = 10
	}
	if o.Stall.Min == 0 {
		o.Stall.Min = 100 * time.Millisecond
	}
	if o.Stall.Max == 0 {
		o.Stall.Max = 2 * time.Second
	}
	if o.Stall.Default == 0 {
		o.Stall.Default = o.Stall.Max
	}
	if o.Eject == 0 {
		o.Eject = 2 * time.Second
	}
	return &Pool{policy: o.Policy, stall: o.Stall, eject: o.Eject, byName: map[string]*Replica{}, changed: make(chan struct{})}
}

// Update replaces the endpoint set. Endpoints that disappear, turn terminating
// or stop being ready start draining; their in-flight streams keep their
// leases. An endpoint that comes back gets a fresh Replica.
func (p *Pool) Update(eps []Endpoint) {
	p.mu.Lock()
	seen := map[string]bool{}
	var next []*Replica
	for _, e := range eps {
		seen[e.Name] = true
		r, ok := p.byName[e.Name]
		if ok && r.url != e.URL {
			r.startDrain()
			ok = false
		}
		if !ok || r.isDraining() && !e.Terminating && e.Ready {
			r = newReplica(e, p.stall)
			p.byName[e.Name] = r
		}
		r.ready.Store(e.Ready && !e.Terminating)
		if e.Terminating || !e.Ready {
			r.startDrain()
		}
		next = append(next, r)
	}
	for name, r := range p.byName {
		if !seen[name] {
			r.startDrain()
			delete(p.byName, name)
		}
	}
	p.replicas = next
	close(p.changed)
	p.changed = make(chan struct{})
	p.mu.Unlock()
}

func (p *Pool) Replicas() []*Replica {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return slices.Clone(p.replicas)
}

func (p *Pool) Get(name string) *Replica {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.byName[name]
}

// SetHealthy is called by the health checker.
func (p *Pool) SetHealthy(r *Replica, ok bool) {
	was := r.healthy.Swap(ok)
	if ok {
		r.ejectUntil.Store(0)
	}
	if was != ok {
		p.mu.Lock()
		close(p.changed)
		p.changed = make(chan struct{})
		p.mu.Unlock()
	}
}

var ErrNoReplica = errors.New("no eligible replica")

// Pick returns a lease on an eligible replica, preferring ones not in
// exclude. When every eligible replica is excluded it reuses one, so a
// request can still finish on the replica that failed it if that replica
// recovered. It waits for a replica until ctx ends.
func (p *Pool) Pick(ctx context.Context, exclude []string) (splice.Lease, error) {
	return p.PickForAttempt(ctx, exclude, nil)
}

// PickForAttempt tries every eligible replica before repeating a failed
// health probe, even if an unprobed replica is temporarily ejected.
func (p *Pool) PickForAttempt(ctx context.Context, exclude, probed []string) (splice.Lease, error) {
	for {
		p.mu.RLock()
		changed := p.changed
		r := p.choose(exclude, probed)
		p.mu.RUnlock()
		if r != nil {
			r.outstanding.Add(1)
			return &lease{r: r, p: p}, nil
		}
		select {
		case <-ctx.Done():
			return nil, ErrNoReplica
		case <-changed:
		case <-time.After(50 * time.Millisecond):
		}
	}
}

func (p *Pool) choose(exclude, probed []string) *Replica {
	now := time.Now()
	// Tiers, best first: not excluded and not ejected; excluded but not
	// ejected; ejected but not excluded; anything ready. Ejection only
	// steers traffic; it never leaves a request with nowhere to go.
	var tiers [8][]*Replica
	for _, r := range p.replicas {
		if !r.ready.Load() || !r.healthy.Load() || r.isDraining() {
			continue
		}
		t := 0
		if slices.Contains(exclude, r.name) {
			t = 1
		}
		if now.UnixNano() < r.ejectUntil.Load() {
			t += 2
		}
		if slices.Contains(probed, r.name) {
			t += 4
		}
		tiers[t] = append(tiers[t], r)
	}
	for _, cands := range tiers {
		if len(cands) > 0 {
			return p.pickFrom(cands)
		}
	}
	return nil
}

func (p *Pool) pickFrom(cands []*Replica) *Replica {
	start := int(p.rr.Add(1)-1) % len(cands)
	if p.policy == RoundRobin {
		return cands[start]
	}
	best := cands[start]
	for i := 1; i < len(cands); i++ {
		c := cands[(start+i)%len(cands)]
		if c.outstanding.Load() < best.outstanding.Load() {
			best = c
		}
	}
	return best
}

type lease struct {
	r    *Replica
	p    *Pool
	once sync.Once
}

func (l *lease) Name() string                { return l.r.name }
func (l *lease) URL() string                 { return l.r.url }
func (l *lease) Draining() <-chan struct{}   { return l.r.Draining() }
func (l *lease) StallTimeout() time.Duration { return l.r.StallTimeout() }
func (l *lease) ObserveGap(d time.Duration)  { l.r.ObserveGap(d) }
func (l *lease) Release()                    { l.once.Do(func() { l.r.outstanding.Add(-1) }) }
func (l *lease) Fail(reason string) {
	l.r.fails.Add(1)
	switch reason {
	case "connect", "reset", "eof", "5xx":
		l.r.ejectUntil.Store(time.Now().Add(l.p.eject).UnixNano())
	}
}
