// Package obs holds Parity's Prometheus metrics and OpenTelemetry setup.
package obs

import (
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

// Metrics implements splice.Observer and the gateway's own counters.
type Metrics struct {
	Registry *prometheus.Registry

	Requests        *prometheus.CounterVec
	ActiveStreams   prometheus.Gauge
	Attempts        *prometheus.CounterVec
	Failovers       *prometheus.CounterVec
	Retries         *prometheus.CounterVec
	TimeToResume    prometheus.Histogram
	Reprefill       prometheus.Histogram
	TTFT            prometheus.Histogram
	ITL             prometheus.Histogram
	FencedChunks    prometheus.Counter
	Aborts          *prometheus.CounterVec
	TextReconciled  *prometheus.CounterVec
	Violations      *prometheus.CounterVec
	ReplicaReady    *prometheus.GaugeVec
	ReplicaInFlight *prometheus.GaugeVec
	Draining        prometheus.Gauge
	CompletionToks  prometheus.Counter
}

func NewMetrics() *Metrics {
	r := prometheus.NewRegistry()
	r.MustRegister(prometheus.NewGoCollector(), prometheus.NewProcessCollector(prometheus.ProcessCollectorOpts{}))
	latency := []float64{.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30}
	m := &Metrics{
		Registry: r,
		Requests: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_requests_total", Help: "Client requests by outcome and HTTP code.",
		}, []string{"outcome", "code"}),
		ActiveStreams: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "parity_active_streams", Help: "Client streams in progress.",
		}),
		Attempts: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_upstream_attempts_total", Help: "Generate calls by replica.",
		}, []string{"replica"}),
		Failovers: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_failovers_total", Help: "Mid-stream splices by reason.",
		}, []string{"reason"}),
		Retries: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_retries_total", Help: "Retries before the first committed token, by reason.",
		}, []string{"reason"}),
		TimeToResume: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name: "parity_time_to_resume_seconds", Help: "Gap between the last text sent before a failover and the first after.",
			Buckets: latency,
		}),
		Reprefill: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name: "parity_reprefill_tokens", Help: "Tokens re-sent as prompt per resumed request.",
			Buckets: prometheus.ExponentialBuckets(16, 2, 12),
		}),
		TTFT: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name: "parity_ttft_seconds", Help: "Time to first token through the gateway.", Buckets: latency,
		}),
		ITL: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name: "parity_inter_token_seconds", Help: "Gap between upstream chunks.",
			Buckets: []float64{.0005, .001, .0025, .005, .01, .02, .05, .1, .25, .5, 1, 2},
		}),
		FencedChunks: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "parity_fenced_chunks_total", Help: "Chunks dropped because they came from an abandoned attempt.",
		}),
		Aborts: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_upstream_aborts_total", Help: "Abort calls to replicas by result.",
		}, []string{"result"}),
		TextReconciled: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_text_reconciled_total", Help: "Splice-time text repairs by kind.",
		}, []string{"kind"}),
		Violations: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "parity_continuity_violations_total", Help: "Internal continuity checks that failed. Expected to stay at zero.",
		}, []string{"kind"}),
		ReplicaReady: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "parity_replica_ready", Help: "1 if the replica takes new requests.",
		}, []string{"replica"}),
		ReplicaInFlight: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "parity_replica_outstanding", Help: "Attempts in flight per replica.",
		}, []string{"replica"}),
		Draining: prometheus.NewGauge(prometheus.GaugeOpts{
			Name: "parity_gateway_draining", Help: "1 while the gateway is shutting down.",
		}),
		CompletionToks: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "parity_completion_tokens_total", Help: "Tokens sent to clients.",
		}),
	}
	r.MustRegister(m.Requests, m.ActiveStreams, m.Attempts, m.Failovers, m.Retries, m.TimeToResume,
		m.Reprefill, m.TTFT, m.ITL, m.FencedChunks, m.Aborts, m.TextReconciled, m.Violations, m.ReplicaReady,
		m.ReplicaInFlight, m.Draining, m.CompletionToks)
	for _, v := range []string{"text_conflict", "usage_mismatch"} {
		m.Violations.WithLabelValues(v)
	}
	for _, reason := range []string{"connect", "reset", "eof", "stall", "drain", "5xx", "error_event", "engine_abort", "engine_error", "overrun", "verify"} {
		m.Failovers.WithLabelValues(reason)
	}
	return m
}

func (m *Metrics) Attempt(replica string)     { m.Attempts.WithLabelValues(replica).Inc() }
func (m *Metrics) Failover(reason string)     { m.Failovers.WithLabelValues(reason).Inc() }
func (m *Metrics) Retry(reason string)        { m.Retries.WithLabelValues(reason).Inc() }
func (m *Metrics) Fenced()                    { m.FencedChunks.Inc() }
func (m *Metrics) Aborted(result string)      { m.Aborts.WithLabelValues(result).Inc() }
func (m *Metrics) Reconciled(kind string)     { m.TextReconciled.WithLabelValues(kind).Inc() }
func (m *Metrics) Violation(kind string)      { m.Violations.WithLabelValues(kind).Inc() }
func (m *Metrics) FirstToken(d time.Duration) { m.TTFT.Observe(d.Seconds()) }
func (m *Metrics) InterToken(d time.Duration) { m.ITL.Observe(d.Seconds()) }
func (m *Metrics) Resume(gap time.Duration, reprefill int) {
	m.TimeToResume.Observe(gap.Seconds())
	m.Reprefill.Observe(float64(reprefill))
}
