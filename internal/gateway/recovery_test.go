package gateway

import (
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/upstream"
)

func checkReleased(t *testing.T, p *balance.Pool) {
	t.Helper()
	for _, r := range p.Replicas() {
		if n := r.Outstanding(); n != 0 {
			t.Errorf("%s has %d outstanding leases", r.Name(), n)
		}
	}
}

// Round robin renders on b, then starts generation on a. A stall keeps a
// ahead of reset replicas in the pool even when they are healthy again.
func TestRecoveryProbesOtherReplicas(t *testing.T) {
	for _, tc := range []struct {
		name              string
		three, healthOnly bool
	}{
		{"hung", false, false}, {"health only", false, true}, {"two hung probes", true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pool := balance.NewPool(balance.Options{Policy: balance.RoundRobin, Stall: balance.StallConfig{Min: 100 * time.Millisecond, Max: 100 * time.Millisecond}})
			var endpoints []balance.Endpoint
			var probes [3]atomic.Int32
			names := []string{"b", "a"}
			if tc.three {
				names = append(names, "c")
			}
			for i, name := range names {
				last := name == "c" || name == "b" && !tc.three
				var started atomic.Bool
				e := replica{rendered: upTo(6), generate: func(w http.ResponseWriter, r *http.Request) {
					if started.Swap(true) {
						if !last {
							t.Error("retried unhealthy replica", name)
						}
						sendChunk(w, []int{6, 7}, "ef", "length")
						return
					}
					if name == "a" {
						sendChunk(w, []int{2, 3}, "ab", "")
						if !tc.healthOnly {
							<-r.Context().Done()
							return
						}
					} else if tc.three && name == "b" {
						sendChunk(w, []int{4}, "c", "")
						<-r.Context().Done()
						return
					} else if tc.three {
						sendChunk(w, []int{5}, "d", "")
					} else {
						sendChunk(w, []int{4, 5}, "cd", "")
					}
					panic(http.ErrAbortHandler)
				}}
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/health" {
						probes[i].Add(1)
						if !last {
							<-r.Context().Done()
						}
						return
					}
					e.ServeHTTP(w, r)
				}))
				t.Cleanup(srv.Close)
				endpoints = append(endpoints, balance.Endpoint{Name: name, URL: srv.URL, Ready: true})
			}
			pool.Update(endpoints)
			up := upstream.New(upstream.Options{})
			engine := splice.NewEngine(splice.Config{MaxSplices: len(names), PickWait: time.Second}, up, pool, nil, nil)
			g := New(Config{}, engine, pool, up, obs.NewMetrics(), nil, nil)
			x := ask(g)
			engine.Wait()
			checkReleased(t, pool)
			if x.Text != "abcdef" || x.Error != "" || x.Finish != "length" {
				t.Errorf("text %q finish %q error %q", x.Text, x.Finish, x.Error)
			}
			for i, name := range names {
				if probes[i].Load() != 1 {
					t.Errorf("%s probed %d times", name, probes[i].Load())
				}
			}
		})
	}
}
