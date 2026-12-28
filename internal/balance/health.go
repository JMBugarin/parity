package balance

import (
	"context"
	"time"
)

// Prober checks one replica.
type Prober func(ctx context.Context, url string) error

// HealthChecker probes every replica on an interval. A replica turns
// unhealthy after Unhealthy consecutive failures and healthy again after
// Healthy consecutive successes.
type HealthChecker struct {
	Pool      *Pool
	Probe     Prober
	Interval  time.Duration
	Timeout   time.Duration
	Unhealthy int
	Healthy   int
	OnChange  func(r *Replica, healthy bool)
}

func (h *HealthChecker) Run(ctx context.Context) {
	if h.Interval == 0 {
		h.Interval = time.Second
	}
	if h.Timeout == 0 {
		h.Timeout = h.Interval
	}
	if h.Unhealthy == 0 {
		h.Unhealthy = 2
	}
	if h.Healthy == 0 {
		h.Healthy = 1
	}
	type streak struct{ fails, oks int }
	seen := map[*Replica]streak{}
	t := time.NewTicker(h.Interval)
	defer t.Stop()
	for {
		// Carry over only current replicas, so retired ones can be freed.
		replicas := h.Pool.Replicas()
		next := make(map[*Replica]streak, len(replicas))
		for _, r := range replicas {
			next[r] = seen[r]
		}
		seen = next
		for _, r := range replicas {
			pctx, cancel := context.WithTimeout(ctx, h.Timeout)
			err := h.Probe(pctx, r.URL())
			cancel()
			if ctx.Err() != nil {
				return
			}
			if err != nil {
				s := streak{fails: seen[r].fails + 1}
				seen[r] = s
				if s.fails >= h.Unhealthy && r.healthy.Load() {
					h.Pool.SetHealthy(r, false)
					if h.OnChange != nil {
						h.OnChange(r, false)
					}
				}
				continue
			}
			s := streak{oks: seen[r].oks + 1}
			seen[r] = s
			if s.oks >= h.Healthy {
				was := r.healthy.Load()
				h.Pool.SetHealthy(r, true)
				if !was && h.OnChange != nil {
					h.OnChange(r, true)
				}
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}
