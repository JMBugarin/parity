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
	fails := map[*Replica]int{}
	oks := map[*Replica]int{}
	t := time.NewTicker(h.Interval)
	defer t.Stop()
	for {
		for _, r := range h.Pool.Replicas() {
			pctx, cancel := context.WithTimeout(ctx, h.Timeout)
			err := h.Probe(pctx, r.URL())
			cancel()
			if ctx.Err() != nil {
				return
			}
			if err != nil {
				oks[r] = 0
				fails[r]++
				if fails[r] >= h.Unhealthy && r.healthy.Load() {
					h.Pool.SetHealthy(r, false)
					if h.OnChange != nil {
						h.OnChange(r, false)
					}
				}
				continue
			}
			fails[r] = 0
			oks[r]++
			if oks[r] >= h.Healthy {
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
