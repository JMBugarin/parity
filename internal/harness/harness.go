// Package harness runs detsim replicas and a gateway in one process, for
// tests and for the E1 fault runner.
package harness

import (
	"context"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strconv"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/detsim"
	"github.com/JMBugarin/parity/internal/gateway"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/upstream"
)

type Options struct {
	Replicas int
	Detsim   detsim.Config
	Splice   splice.Config
	Gateway  gateway.Config
	Stall    balance.StallConfig
	Policy   balance.Policy
	// HealthInterval enables active health checks.
	HealthInterval time.Duration
}

type Cluster struct {
	Engines []*detsim.Server
	Servers []*httptest.Server
	Pool    *balance.Pool
	Splice  *splice.Engine
	Gateway *gateway.Gateway
	GW      *httptest.Server
	Metrics *obs.Metrics
	Client  *http.Client

	cancel context.CancelFunc
	done   chan struct{}
}

func Start(o Options) *Cluster {
	if o.Replicas == 0 {
		o.Replicas = 2
	}
	c := &Cluster{done: make(chan struct{})}
	var eps []balance.Endpoint
	for i := 0; i < o.Replicas; i++ {
		cfg := o.Detsim
		cfg.Name = "engine-" + string(rune('a'+i))
		e := detsim.New(cfg)
		ts := httptest.NewServer(e)
		c.Engines = append(c.Engines, e)
		c.Servers = append(c.Servers, ts)
		eps = append(eps, balance.Endpoint{Name: cfg.Name, URL: ts.URL, Ready: true})
	}
	c.Pool = balance.NewPool(balance.Options{Policy: o.Policy, Stall: o.Stall, Eject: 200 * time.Millisecond})
	c.Pool.Update(eps)
	c.Metrics = obs.NewMetrics()
	up := upstream.New(upstream.Options{CallTimeout: 2 * time.Second})
	c.Splice = splice.NewEngine(o.Splice, up, c.Pool, c.Metrics, nil)
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	if len(o.Gateway.ForwardPrefixes) == 0 {
		o.Gateway.ForwardPrefixes = []string{"X-Detsim-"}
	}
	c.Gateway = gateway.New(o.Gateway, c.Splice, c.Pool, up, c.Metrics, nil, log)
	c.GW = httptest.NewServer(c.Gateway)
	c.Client = &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256}}
	ctx, cancel := context.WithCancel(context.Background())
	c.cancel = cancel
	if o.HealthInterval > 0 {
		hc := &balance.HealthChecker{Pool: c.Pool, Probe: up.Health, Interval: o.HealthInterval}
		go func() {
			defer close(c.done)
			hc.Run(ctx)
		}()
	} else {
		close(c.done)
	}
	return c
}

// Close stops everything and waits for background work.
func (c *Cluster) Close() {
	c.cancel()
	<-c.done
	c.GW.Close()
	c.Splice.Wait()
	for _, s := range c.Servers {
		s.Close()
	}
	c.Client.CloseIdleConnections()
}

// Idle waits until no engine has a generation running.
func (c *Cluster) Idle(ctx context.Context) error {
	for _, e := range c.Engines {
		if err := e.WaitIdle(ctx); err != nil {
			return err
		}
	}
	return nil
}

// Name returns replica i's name.
func Name(i int) string { return "engine-" + strconv.Itoa(i) }
