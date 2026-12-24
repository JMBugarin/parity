// Package gateway serves the OpenAI chat completions API and runs each
// request through the splice engine (or, in passthrough mode, forwards it
// to one replica's own chat endpoint as a no-failover baseline).
package gateway

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus/promhttp"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/sse"
	"github.com/JMBugarin/parity/internal/upstream"
)

type Config struct {
	// Mode is "splice" (default) or "passthrough".
	Mode             string
	DefaultMaxTokens int
	MaxBodyBytes     int64
	// ForwardPrefixes lists client header prefixes copied to every
	// upstream call, e.g. "X-Detsim-" for fault injection in tests.
	ForwardPrefixes []string
	RequestTimeout  time.Duration
	RenderRetries   int
}

type Gateway struct {
	cfg     Config
	engine  *splice.Engine
	pool    *balance.Pool
	up      *upstream.Client
	metrics *obs.Metrics
	tracer  trace.Tracer
	log     *slog.Logger
	mux     *http.ServeMux

	draining atomic.Bool
	active   atomic.Int64

	passTransport http.RoundTripper
}

func New(cfg Config, engine *splice.Engine, pool *balance.Pool, up *upstream.Client, m *obs.Metrics, tracer trace.Tracer, log *slog.Logger) *Gateway {
	if cfg.Mode == "" {
		cfg.Mode = "splice"
	}
	if cfg.DefaultMaxTokens == 0 {
		cfg.DefaultMaxTokens = 1024
	}
	if cfg.MaxBodyBytes == 0 {
		cfg.MaxBodyBytes = 8 << 20
	}
	if cfg.RequestTimeout == 0 {
		cfg.RequestTimeout = 10 * time.Minute
	}
	if cfg.RenderRetries == 0 {
		cfg.RenderRetries = 2
	}
	if tracer == nil {
		tracer = noop.NewTracerProvider().Tracer("parity")
	}
	g := &Gateway{cfg: cfg, engine: engine, pool: pool, up: up, metrics: m, tracer: tracer, log: log, mux: http.NewServeMux(),
		passTransport: upstream.NewTransport(upstream.Options{})}
	g.mux.HandleFunc("POST /v1/chat/completions", g.handleChat)
	g.mux.HandleFunc("GET /v1/models", g.handleModels)
	g.mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusOK) })
	g.mux.HandleFunc("GET /ready", g.handleReady)
	g.mux.HandleFunc("GET /debug/replicas", g.handleReplicas)
	g.mux.Handle("GET /metrics", promhttp.HandlerFor(m.Registry, promhttp.HandlerOpts{}))
	return g
}

func (g *Gateway) ServeHTTP(w http.ResponseWriter, r *http.Request) { g.mux.ServeHTTP(w, r) }

// StartDrain makes /ready fail so load balancers stop sending new requests.
// Requests that still arrive are served.
func (g *Gateway) StartDrain() {
	g.draining.Store(true)
	g.metrics.Draining.Set(1)
}

// Active reports client requests in progress.
func (g *Gateway) Active() int64 { return g.active.Load() }

func (g *Gateway) handleReady(w http.ResponseWriter, r *http.Request) {
	if g.draining.Load() {
		http.Error(w, "draining", http.StatusServiceUnavailable)
		return
	}
	now := time.Now()
	for _, rep := range g.pool.Replicas() {
		if rep.Eligible(now) {
			w.WriteHeader(http.StatusOK)
			return
		}
	}
	http.Error(w, "no ready replica", http.StatusServiceUnavailable)
}

func (g *Gateway) handleReplicas(w http.ResponseWriter, r *http.Request) {
	type rep struct {
		Name         string `json:"name"`
		URL          string `json:"url"`
		Eligible     bool   `json:"eligible"`
		Outstanding  int64  `json:"outstanding"`
		StallTimeout string `json:"stall_timeout"`
	}
	var out []rep
	now := time.Now()
	for _, x := range g.pool.Replicas() {
		out = append(out, rep{x.Name(), x.URL(), x.Eligible(now), x.Outstanding(), x.StallTimeout().String()})
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}

func (g *Gateway) handleModels(w http.ResponseWriter, r *http.Request) {
	l, err := g.pool.Pick(r.Context(), nil)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "no replica available")
		return
	}
	defer l.Release()
	req, _ := http.NewRequestWithContext(r.Context(), http.MethodGet, l.URL()+"/v1/models", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	defer resp.Body.Close()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(errorBody(code, msg))
}

func errorBody(code int, msg string) map[string]any {
	typ := "server_error"
	if code >= 400 && code < 500 {
		typ = "invalid_request_error"
	}
	return map[string]any{"error": map[string]any{"message": msg, "type": typ, "param": nil, "code": code}}
}

func newID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// clientRequest holds the fields the gateway itself reads. The whole body is
// still forwarded to /render, so the chat template sees everything.
type clientRequest struct {
	Model         string `json:"model"`
	Stream        bool   `json:"stream"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	N              *int `json:"n"`
	Logprobs       bool `json:"logprobs"`
	UseBeamSearch  bool `json:"use_beam_search"`
	ReturnTokenIDs bool `json:"return_token_ids"`
}

func (g *Gateway) forwardHeaders(r *http.Request) http.Header {
	h := http.Header{}
	for k, v := range r.Header {
		for _, p := range g.cfg.ForwardPrefixes {
			if strings.HasPrefix(http.CanonicalHeaderKey(k), http.CanonicalHeaderKey(p)) {
				h[k] = v
			}
		}
	}
	return h
}

func (g *Gateway) handleChat(w http.ResponseWriter, r *http.Request) {
	g.active.Add(1)
	g.metrics.ActiveStreams.Inc()
	defer func() {
		g.active.Add(-1)
		g.metrics.ActiveStreams.Dec()
	}()
	ctx, cancel := context.WithTimeout(r.Context(), g.cfg.RequestTimeout)
	defer cancel()
	ctx = propagation.TraceContext{}.Extract(ctx, propagation.HeaderCarrier(r.Header))
	ctx, span := g.tracer.Start(ctx, "chat.completions", trace.WithSpanKind(trace.SpanKindServer))
	defer span.End()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, g.cfg.MaxBodyBytes))
	if err != nil {
		g.reject(w, span, http.StatusRequestEntityTooLarge, "request body too large")
		return
	}
	var cr clientRequest
	if err := json.Unmarshal(body, &cr); err != nil {
		g.reject(w, span, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	switch {
	case cr.N != nil && *cr.N != 1:
		g.reject(w, span, http.StatusBadRequest, "parity supports n=1 only")
		return
	case cr.Logprobs:
		g.reject(w, span, http.StatusBadRequest, "parity does not return logprobs")
		return
	case cr.UseBeamSearch:
		g.reject(w, span, http.StatusBadRequest, "parity does not support beam search")
		return
	}
	if g.cfg.Mode == "passthrough" {
		g.passthrough(ctx, w, r, body, span)
		return
	}

	id := r.Header.Get("X-Request-Id")
	if id == "" || len(id) > 64 || strings.ContainsAny(id, " \t\r\n/") {
		id = newID()
	}
	span.SetAttributes(attribute.String("parity.request_id", id))
	fwd := g.forwardHeaders(r)
	rendered, code, err := g.render(ctx, body, fwd, id)
	if err != nil {
		g.reject(w, span, code, err.Error())
		return
	}
	maxTok, ok := rendered.Int("max_tokens")
	if !ok || maxTok <= 0 {
		maxTok = g.cfg.DefaultMaxTokens
	}
	minTok, _ := rendered.Int("min_tokens")
	include, _ := rendered.Bool("include_stop_str_in_output")
	model := rendered.Model
	if model == "" {
		model = cr.Model
	}
	req := &splice.Request{
		ID:          id,
		Rendered:    rendered,
		Model:       model,
		Stops:       rendered.Stops(),
		IncludeStop: include,
		MaxTokens:   maxTok,
		MinTokens:   minTok,
		Header:      fwd,
	}
	out := &output{
		w: w, id: "chatcmpl-" + id, model: cr.Model, created: time.Now().Unix(),
		stream: cr.Stream, usage: cr.StreamOptions != nil && cr.StreamOptions.IncludeUsage,
		tokenIDs: cr.ReturnTokenIDs, debug: r.Header.Get("X-Parity-Debug") == "1",
	}
	if out.model == "" {
		out.model = model
	}
	res := g.engine.Run(ctx, req, out)
	out.finish(res)
	g.metrics.CompletionToks.Add(float64(res.CompletionTokens))
	span.SetAttributes(
		attribute.Int("parity.failovers", res.Failovers),
		attribute.Int("parity.completion_tokens", res.CompletionTokens),
		attribute.Int("parity.reprefill_tokens", res.ReprefillTokens),
		attribute.String("parity.finish_reason", res.FinishReason),
	)
	switch {
	case res.Err == nil:
		g.metrics.Requests.WithLabelValues("ok", "200").Inc()
	case errors.Is(res.Err, splice.ErrClientGone):
		g.metrics.Requests.WithLabelValues("client_cancel", "499").Inc()
	default:
		span.SetStatus(codes.Error, res.Err.Error())
		g.metrics.Requests.WithLabelValues("error", strconv.Itoa(res.Code)).Inc()
	}
}

func (g *Gateway) reject(w http.ResponseWriter, span trace.Span, code int, msg string) {
	span.SetStatus(codes.Error, msg)
	g.metrics.Requests.WithLabelValues("rejected", strconv.Itoa(code)).Inc()
	writeError(w, code, msg)
}

// render applies the chat template once, on any replica, retrying on
// another replica if one is down.
func (g *Gateway) render(ctx context.Context, body []byte, fwd http.Header, id string) (*upstream.Rendered, int, error) {
	var m map[string]json.RawMessage
	_ = json.Unmarshal(body, &m)
	m["stream"] = json.RawMessage("false")
	delete(m, "stream_options")
	delete(m, "return_token_ids")
	rb, _ := json.Marshal(m)
	ctx, span := g.tracer.Start(ctx, "render")
	defer span.End()
	hdr := fwd.Clone()
	hdr.Set("X-Request-Id", id)
	var failed []string
	var lastErr error
	for i := 0; i <= g.cfg.RenderRetries; i++ {
		l, err := g.pool.Pick(ctx, failed)
		if err != nil {
			return nil, http.StatusServiceUnavailable, errors.New("no replica available")
		}
		span.SetAttributes(attribute.String("parity.replica", l.Name()))
		rd, err := g.up.Render(ctx, l.URL(), rb, hdr)
		l.Release()
		if err == nil {
			return rd, 0, nil
		}
		lastErr = err
		var ue *upstream.Error
		if errors.As(err, &ue) && !ue.Retryable() {
			code := ue.Status
			if code == 0 {
				code = http.StatusBadGateway
			}
			return nil, code, err
		}
		failed = append(failed, l.Name())
	}
	span.SetStatus(codes.Error, lastErr.Error())
	return nil, http.StatusBadGateway, lastErr
}

// output is the splice.Sink for one client response. Headers are delayed
// until the first committed output, so a request that fails before any
// token still gets a real HTTP error status.
type output struct {
	w        http.ResponseWriter
	sw       *sse.Writer
	id       string
	model    string
	created  int64
	stream   bool
	usage    bool
	tokenIDs bool
	debug    bool

	started bool
	broken  bool
	text    strings.Builder
	ids     []int
	buf     []byte
}

type delta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

type chunkChoice struct {
	Index        int     `json:"index"`
	Delta        delta   `json:"delta"`
	Logprobs     any     `json:"logprobs"`
	FinishReason *string `json:"finish_reason"`
	StopReason   any     `json:"stop_reason,omitempty"`
	TokenIDs     []int   `json:"token_ids,omitempty"`
}

type chunk struct {
	ID      string        `json:"id"`
	Object  string        `json:"object"`
	Created int64         `json:"created"`
	Model   string        `json:"model"`
	Choices []chunkChoice `json:"choices"`
	Usage   *usage        `json:"usage,omitempty"`
}

type usage struct {
	PromptTokens     int          `json:"prompt_tokens"`
	CompletionTokens int          `json:"completion_tokens"`
	TotalTokens      int          `json:"total_tokens"`
	Parity           *parityUsage `json:"parity,omitempty"`
}

type parityUsage struct {
	ReprefillTokens int                  `json:"reprefill_tokens"`
	Failovers       int                  `json:"failovers"`
	Attempts        []splice.AttemptInfo `json:"attempts"`
}

func (o *output) begin() {
	if o.started {
		return
	}
	o.started = true
	if !o.stream {
		return
	}
	h := o.w.Header()
	h.Set("Content-Type", "text/event-stream; charset=utf-8")
	h.Set("Cache-Control", "no-cache")
	h.Set("X-Accel-Buffering", "no")
	o.w.WriteHeader(http.StatusOK)
	o.sw = sse.NewWriter(o.w)
	o.send(chunk{Choices: []chunkChoice{{Delta: delta{Role: "assistant"}}}}, true)
}

func (o *output) send(c chunk, role bool) error {
	c.ID, c.Object, c.Created, c.Model = o.id, "chat.completion.chunk", o.created, o.model
	b, _ := json.Marshal(c)
	if role {
		// {"role":"assistant","content":""}, as vLLM sends it.
		b = []byte(strings.Replace(string(b), `"delta":{"role":"assistant"}`, `"delta":{"role":"assistant","content":""}`, 1))
	}
	if err := o.sw.Data(b); err != nil {
		o.broken = true
		return err
	}
	return nil
}

func (o *output) Delta(text string, ids []int) error {
	if o.broken {
		return splice.ErrClientGone
	}
	o.text.WriteString(text)
	o.ids = append(o.ids, ids...)
	if !o.stream {
		o.started = true
		return nil
	}
	if text == "" && (!o.tokenIDs || len(ids) == 0) {
		return nil
	}
	o.begin()
	c := chunkChoice{Delta: delta{Content: text}}
	if o.tokenIDs {
		c.TokenIDs = ids
	}
	return o.send(chunk{Choices: []chunkChoice{c}}, false)
}

func (o *output) Note(n splice.Note) {
	if !o.stream || !o.debug {
		return
	}
	o.begin()
	_ = o.sw.Comment("parity resume attempt=" + strconv.Itoa(n.Attempt) + " replica=" + n.Replica +
		" from=" + n.From + " reason=" + n.Reason + " at=" + strconv.Itoa(n.Committed))
}

func (o *output) finish(res *splice.Result) {
	if o.broken {
		return
	}
	pu := &parityUsage{ReprefillTokens: res.ReprefillTokens, Failovers: res.Failovers, Attempts: res.Attempts}
	u := &usage{PromptTokens: res.PromptTokens, CompletionTokens: res.CompletionTokens, TotalTokens: res.PromptTokens + res.CompletionTokens, Parity: pu}
	if res.Err != nil {
		if errors.Is(res.Err, splice.ErrClientGone) {
			return
		}
		if !o.started || !o.stream {
			writeError(o.w, res.Code, res.Err.Error())
			return
		}
		b, _ := json.Marshal(errorBody(res.Code, res.Err.Error()))
		_ = o.sw.Data(b)
		_ = o.sw.Data([]byte("[DONE]"))
		return
	}
	fr := res.FinishReason
	if !o.stream {
		msg := map[string]any{"role": "assistant", "content": o.text.String()}
		choice := map[string]any{"index": 0, "message": msg, "logprobs": nil, "finish_reason": fr, "stop_reason": res.StopReason}
		if o.tokenIDs {
			choice["token_ids"] = nonNil(o.ids)
		}
		resp := map[string]any{"id": o.id, "object": "chat.completion", "created": o.created, "model": o.model,
			"choices": []any{choice}, "usage": u}
		o.w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(o.w).Encode(resp)
		return
	}
	o.begin()
	_ = o.send(chunk{Choices: []chunkChoice{{FinishReason: &fr, StopReason: res.StopReason}}}, false)
	if o.usage {
		_ = o.send(chunk{Choices: []chunkChoice{}, Usage: u}, false)
	}
	_ = o.sw.Data([]byte("[DONE]"))
}

func nonNil(ids []int) []int {
	if ids == nil {
		return []int{}
	}
	return ids
}
