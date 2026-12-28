// Command parity-gateway serves OpenAI chat completions in front of vLLM
// replicas and keeps each stream going when the replica serving it fails.
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/gateway"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/upstream"
)

func main() {
	var (
		addr          = flag.String("addr", ":8080", "listen address")
		mode          = flag.String("mode", "splice", "splice or passthrough")
		replicas      = flag.String("replicas", "", "static replicas: name=http://host:port,...")
		replicasDNS   = flag.String("replicas-dns", "", "headless service host:port to resolve for replicas")
		replicasK8s   = flag.String("replicas-k8s", "", "namespace/service:port to watch through EndpointSlices")
		policy        = flag.String("policy", "least-outstanding", "round-robin or least-outstanding")
		outputMode    = flag.String("output-mode", "text", "text (vLLM detokenizes) or tokens (placeholder text)")
		verify        = flag.Bool("verify-splice", true, "check committed text with /v1/completions/derender at every splice")
		maxSplices    = flag.Int("max-splices", 2, "failovers allowed after the first token")
		maxRetries    = flag.Int("max-retries", 2, "retries allowed before the first token")
		firstToken    = flag.Duration("first-token-timeout", 30*time.Second, "longest wait for a first token")
		stallMult     = flag.Float64("stall-multiplier", 10, "stall timeout as a multiple of a replica's inter-token p99")
		stallMin      = flag.Duration("stall-min", 100*time.Millisecond, "lower bound of the stall timeout")
		stallMax      = flag.Duration("stall-max", 2*time.Second, "upper bound of the stall timeout")
		drainGrace    = flag.Duration("drain-grace", 5*time.Second, "time a stream may stay on a draining replica")
		abortTimeout  = flag.Duration("abort-timeout", 250*time.Millisecond, "deadline for abort calls")
		reqTimeout    = flag.Duration("request-timeout", 10*time.Minute, "overall request deadline")
		maxTokens     = flag.Int("default-max-tokens", 1024, "max_tokens when render does not resolve one")
		forward       = flag.String("forward-header-prefixes", "", "client header prefixes to forward upstream, e.g. X-Detsim-")
		healthEvery   = flag.Duration("health-interval", time.Second, "replica health probe interval (0 disables)")
		shutdownDelay = flag.Duration("shutdown-delay", 5*time.Second, "time between failing readiness and closing the listener")
		grace         = flag.Duration("shutdown-grace", 120*time.Second, "time in-flight streams get to finish on shutdown")
		logLevel      = flag.String("log-level", "info", "debug, info, warn or error")
		faults        = flag.Bool("fault-injection", false, "honor X-Parity-Fault on requests (experiments only)")
	)
	flag.Parse()

	var lvl slog.Level
	_ = lvl.UnmarshalText([]byte(*logLevel))
	log := slog.New(slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: lvl}))

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	tracer, shutdownTracing, err := obs.SetupTracing(ctx, "parity-gateway")
	if err != nil {
		log.Error("tracing", "err", err)
		os.Exit(1)
	}
	metrics := obs.NewMetrics()
	pool := balance.NewPool(balance.Options{
		Policy: balance.Policy(*policy),
		Stall:  balance.StallConfig{Multiplier: *stallMult, Min: *stallMin, Max: *stallMax, Default: *stallMax},
	})
	bg, cancelBG := context.WithCancel(context.Background())
	defer cancelBG()
	switch {
	case *replicas != "":
		eps, err := balance.ParseStatic(*replicas)
		if err != nil {
			log.Error("replicas", "err", err)
			os.Exit(2)
		}
		pool.Update(eps)
	case *replicasDNS != "":
		go balance.WatchDNS(bg, pool, *replicasDNS, "http", time.Second, log)
	case *replicasK8s != "":
		nsSvc, port, _ := strings.Cut(*replicasK8s, ":")
		ns, svc, ok := strings.Cut(nsSvc, "/")
		if !ok {
			log.Error("--replicas-k8s wants namespace/service:port")
			os.Exit(2)
		}
		go func() {
			if err := balance.WatchEndpointSlices(bg, pool, ns, svc, port, time.Second, log); err != nil {
				log.Error("endpointslice discovery", "err", err)
				os.Exit(1)
			}
		}()
	default:
		log.Error("one of --replicas, --replicas-dns or --replicas-k8s is required")
		os.Exit(2)
	}

	uo := upstream.Options{}
	if *faults {
		uo.Transport = &upstream.FaultTransport{Base: upstream.NewTransport(uo)}
		*forward += ",X-Parity-Fault"
		log.Warn("fault injection enabled")
	}
	up := upstream.New(uo)
	if *healthEvery > 0 {
		hc := &balance.HealthChecker{Pool: pool, Probe: up.Health, Interval: *healthEvery, OnChange: func(r *balance.Replica, ok bool) {
			log.Info("replica health", "replica", r.Name(), "healthy", ok)
		}}
		go hc.Run(bg)
	}
	go reportReplicas(bg, pool, metrics)

	engine := splice.NewEngine(splice.Config{
		MaxSplices:        *maxSplices,
		MaxRetries:        *maxRetries,
		FirstTokenTimeout: *firstToken,
		AbortTimeout:      *abortTimeout,
		DrainGrace:        *drainGrace,
		OutputMode:        *outputMode,
		VerifySplice:      *verify,
	}, up, pool, metrics, tracer)
	var prefixes []string
	for _, p := range strings.Split(*forward, ",") {
		if p = strings.TrimSpace(p); p != "" {
			prefixes = append(prefixes, p)
		}
	}
	gw := gateway.New(gateway.Config{
		Mode:             *mode,
		DefaultMaxTokens: *maxTokens,
		ForwardPrefixes:  prefixes,
		RequestTimeout:   *reqTimeout,
		RenderRetries:    *maxRetries,
	}, engine, pool, up, metrics, tracer, log)

	srv := &http.Server{Addr: *addr, Handler: gw, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: 2 * time.Minute}
	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		log.Error("listen", "err", err)
		os.Exit(1)
	}
	log.Info("parity-gateway listening", "addr", ln.Addr().String(), "mode", *mode)
	errCh := make(chan error, 1)
	go func() { errCh <- srv.Serve(ln) }()

	select {
	case err := <-errCh:
		log.Error("server", "err", err)
		os.Exit(1)
	case <-ctx.Done():
	}
	// Drain: fail readiness, keep serving while load balancers notice, then
	// stop accepting and give in-flight streams the grace period.
	log.Info("draining", "active", gw.Active(), "shutdown_delay", shutdownDelay.String())
	gw.StartDrain()
	time.Sleep(*shutdownDelay)
	sctx, cancel := context.WithTimeout(context.Background(), *grace)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Warn("shutdown grace expired", "active", gw.Active(), "err", err)
		_ = srv.Close()
	}
	engine.Wait()
	cancelBG()
	_ = shutdownTracing(context.Background())
	log.Info("stopped")
}

func reportReplicas(ctx context.Context, pool *balance.Pool, m *obs.Metrics) {
	t := time.NewTicker(time.Second)
	defer t.Stop()
	seen := map[string]bool{}
	for {
		now := time.Now()
		cur := map[string]bool{}
		for _, r := range pool.Replicas() {
			cur[r.Name()] = true
			v := 0.0
			if r.Eligible(now) {
				v = 1
			}
			m.ReplicaReady.WithLabelValues(r.Name()).Set(v)
			m.ReplicaInFlight.WithLabelValues(r.Name()).Set(float64(r.Outstanding()))
		}
		for name := range seen {
			if !cur[name] {
				m.ReplicaReady.DeleteLabelValues(name)
				m.ReplicaInFlight.DeleteLabelValues(name)
			}
		}
		seen = cur
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}
