// Package splice runs one client request across replica attempts. It keeps
// the token accounting that makes a mid-stream failover invisible to the
// client: which tokens are committed, which text has been sent, where stop
// strings are, and what each attempt must be told to continue.
package splice

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/JMBugarin/parity/internal/upstream"
)

// Upstream is the part of the vLLM client the engine needs.
type Upstream interface {
	Health(context.Context, string) error
	Generate(ctx context.Context, base string, body []byte, hdr http.Header) (*upstream.Stream, error)
	Abort(ctx context.Context, base string, ids ...string) error
	Detokenize(ctx context.Context, base, model string, ids []int) (string, error)
}

// Lease is a replica held for one attempt.
type Lease interface {
	Name() string
	URL() string
	// Draining is closed when the replica leaves the ready set.
	Draining() <-chan struct{}
	// StallTimeout is how long the replica may go without a chunk.
	StallTimeout() time.Duration
	ObserveGap(time.Duration)
	// Fail records a failure that should keep new requests away for a while.
	Fail(reason string)
	Release()
}

// Picker chooses replicas. Pick avoids the names in exclude when it can.
type Picker interface {
	Pick(ctx context.Context, exclude []string) (Lease, error)
}

// Observer receives events for metrics. Every method must be cheap.
type Observer interface {
	Attempt(replica string)
	Failover(reason string)
	Retry(reason string)
	Resume(gap time.Duration, reprefill int)
	Fenced()
	Aborted(result string)
	Reconciled(kind string)
	FirstToken(d time.Duration)
	InterToken(d time.Duration)
	Violation(kind string)
}

type nopObserver struct{}

func (nopObserver) Attempt(string)            {}
func (nopObserver) Failover(string)           {}
func (nopObserver) Retry(string)              {}
func (nopObserver) Resume(time.Duration, int) {}
func (nopObserver) Fenced()                   {}
func (nopObserver) Aborted(string)            {}
func (nopObserver) Reconciled(string)         {}
func (nopObserver) FirstToken(time.Duration)  {}
func (nopObserver) InterToken(time.Duration)  {}
func (nopObserver) Violation(string)          {}

type Config struct {
	// MaxSplices bounds failovers after the first committed token. Zero
	// means none.
	MaxSplices int
	// MaxRetries bounds plain retries before the first committed token.
	// Zero means none.
	MaxRetries int
	// FirstTokenTimeout bounds an attempt from dispatch to its first token.
	FirstTokenTimeout time.Duration
	AbortTimeout      time.Duration
	// DrainGrace is how long a stream may stay on a draining replica
	// before it is moved.
	DrainGrace time.Duration
	// OutputMode is "text" (vLLM detokenizes) or "tokens" (the gateway
	// renders placeholder text, for engines without a tokenizer).
	OutputMode string
	// VerifySplice checks the committed text against /detokenize on the
	// new replica at every splice. An attempt whose text cannot be checked
	// is abandoned.
	VerifySplice bool
	// PickWait is how long to wait for any replica to become available.
	PickWait time.Duration
}

func (c *Config) defaults() {
	if c.FirstTokenTimeout == 0 {
		c.FirstTokenTimeout = 30 * time.Second
	}
	if c.AbortTimeout == 0 {
		c.AbortTimeout = 250 * time.Millisecond
	}
	if c.DrainGrace == 0 {
		c.DrainGrace = 5 * time.Second
	}
	if c.OutputMode == "" {
		c.OutputMode = "text"
	}
	if c.PickWait == 0 {
		c.PickWait = 2 * time.Second
	}
}

type Engine struct {
	cfg    Config
	up     Upstream
	picker Picker
	obs    Observer
	tracer trace.Tracer
	// inflight counts upstream reader goroutines, for leak checks.
	inflight atomic.Int64
	bg       sync.WaitGroup
}

// Wait blocks until background aborts and verifications have finished.
func (e *Engine) Wait() { e.bg.Wait() }

func NewEngine(cfg Config, up Upstream, picker Picker, obs Observer, tracer trace.Tracer) *Engine {
	cfg.defaults()
	if obs == nil {
		obs = nopObserver{}
	}
	if tracer == nil {
		tracer = noop.NewTracerProvider().Tracer("parity")
	}
	return &Engine{cfg: cfg, up: up, picker: picker, obs: obs, tracer: tracer}
}

func (e *Engine) Config() Config { return e.cfg }

// Readers reports running upstream reader goroutines.
func (e *Engine) Readers() int64 { return e.inflight.Load() }

// Request is one client request after rendering.
type Request struct {
	ID          string
	Rendered    *upstream.Rendered
	Model       string
	Stops       []string
	IncludeStop bool
	MaxTokens   int
	MinTokens   int
	// Header is forwarded on every generate call.
	Header http.Header
}

// Sink receives committed output in order.
type Sink interface {
	// Delta sends text and the IDs of tokens committed with it. Either may
	// be empty.
	Delta(text string, ids []int) error
	// Note reports a splice, for debug comments.
	Note(n Note)
}

// Note describes one failover as seen by the gateway.
type Note struct {
	Attempt   int
	Replica   string
	From      string
	Reason    string
	Committed int
	Gap       time.Duration
}

// AttemptInfo summarizes one attempt.
type AttemptInfo struct {
	N         int    `json:"attempt"`
	Replica   string `json:"replica"`
	StartAt   int    `json:"start_at"`
	Tokens    int    `json:"tokens"`
	End       string `json:"end"`
	Reprefill int    `json:"reprefill_tokens"`
}

// Result is the outcome of Run.
type Result struct {
	FinishReason     string
	StopReason       any
	PromptTokens     int
	CompletionTokens int
	ReprefillTokens  int
	Failovers        int
	Attempts         []AttemptInfo
	// Err is set when the request failed; Code is the HTTP status to use
	// if nothing has been sent yet.
	Err  error
	Code int
}

var (
	// ErrClientGone means the client disconnected.
	ErrClientGone = errors.New("client disconnected")
	// ErrDeadline means the request ran out of time.
	ErrDeadline = errors.New("request timed out")
)

type event struct {
	attempt int
	chunk   *upstream.Chunk
	err     error
	at      time.Time
}

type attempt struct {
	n         int
	lease     Lease
	engineID  string
	ctx       context.Context
	cancel    context.CancelFunc
	abandoned chan struct{}
	once      sync.Once
	stalled   atomic.Bool
	span      trace.Span
	startAt   int
	tokens    int
	firstAt   time.Time
	lastAt    time.Time

	verify    chan verdict
	names     map[int]string
	ptailText *string
	cut       *cut
}

// cut tracks the decoded and streamed prefixes of a verified attempt.
type cut struct {
	base  string // decode at the cut, before new tokens
	chars int    // in the prompt after the text sent, with replacement characters
	sent  string // before the resume
	raw   string // the replica's text since the resume
}

func (a *attempt) abandon() {
	a.once.Do(func() { close(a.abandoned) })
	a.cancel()
}

// release lets a finished attempt's reader drain the rest of the stream so
// the connection can be reused.
func (a *attempt) release() {
	a.once.Do(func() { close(a.abandoned) })
}

type verdict struct {
	decoded  string
	missing  string
	cut      int
	conflict bool
	err      error
}

type session struct {
	e   *Engine
	req *Request
	ctx context.Context
	snk Sink

	prompt    []int
	committed []int
	tentative []int
	text      strings.Builder
	stop      *StopMatcher

	events   chan event
	attempts []*attempt
	failed   []string
	splices  int
	retries  int
	// pinned is set for structured outputs. vLLM starts their grammar again
	// for every request, so no other replica can continue one.
	pinned bool

	res        Result
	started    time.Time
	lastSendAt time.Time
	failAt     time.Time
	resumeGap  bool
}

// Run serves the request, failing over as needed, and returns when the
// stream is complete, has failed, or the client has gone.
func (e *Engine) Run(ctx context.Context, req *Request, snk Sink) *Result {
	s := &session{
		e: e, req: req, ctx: ctx, snk: snk,
		prompt:  req.Rendered.TokenIDs,
		stop:    NewStopMatcher(req.Stops, req.IncludeStop),
		events:  make(chan event, 64),
		started: time.Now(),
	}
	s.res.PromptTokens = len(s.prompt)
	so := string(req.Rendered.Sampling["structured_outputs"])
	s.pinned = so != "" && so != "null"
	defer s.cleanup()
	s.run()
	return &s.res
}

func (s *session) cleanup() {
	for _, a := range s.attempts {
		if mut == MutNoFence {
			continue
		}
		a.abandon()
	}
}

func (s *session) remaining() int { return s.req.MaxTokens - len(s.committed) }

func (s *session) run() {
	for {
		lease, err := s.pick()
		if s.ctx.Err() != nil {
			if err == nil {
				lease.Release()
			}
			s.gone(nil)
			return
		}
		if err != nil {
			s.fail(err, http.StatusServiceUnavailable)
			return
		}
		a, err := s.start(lease)
		if err != nil {
			lease.Release()
			if s.res.Err != nil {
				return
			}
			continue
		}
		done := s.consume(a)
		lease.Release()
		if done {
			return
		}
	}
}

func (s *session) pick() (Lease, error) {
	ctx, cancel := context.WithTimeout(s.ctx, s.e.cfg.PickWait)
	defer cancel()
	for {
		l, err := s.e.picker.Pick(ctx, s.failed)
		if err != nil {
			return nil, fmt.Errorf("no replica available: %w", err)
		}
		if !slices.Contains(s.failed, l.Name()) || s.e.up.Health(ctx, l.URL()) == nil {
			return l, nil
		}
		// A failed probe costs no retry or splice. Release the lease
		// before sleeping so other requests can pick independently.
		l.Release()
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("no replica recovered: %w", ctx.Err())
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// gone ends the request because its context did: either the client left or
// time ran out.
func (s *session) gone(a *attempt) {
	end, err, code := "client_cancel", ErrClientGone, 499
	if errors.Is(s.ctx.Err(), context.DeadlineExceeded) {
		end, err, code = "deadline", ErrDeadline, http.StatusGatewayTimeout
	}
	if a != nil {
		s.endAttempt(a, end)
		s.abortAsync(a, end)
	}
	s.fail(err, code)
}

func (s *session) fail(err error, code int) {
	if code == 0 {
		code = http.StatusBadGateway
	}
	if s.res.Err == nil {
		s.res.Err, s.res.Code = err, code
	}
	s.res.CompletionTokens = len(s.committed)
	if mut == MutUsageLastAttempt && len(s.attempts) > 0 {
		s.res.CompletionTokens = s.attempts[len(s.attempts)-1].tokens
	}
}

// finish completes the request.
func (s *session) finish(reason string, stopReason any) {
	if reason != "stop-string" {
		if out := s.stop.Flush(); out != "" {
			s.deliver(out, nil)
		}
	}
	if reason == "stop-string" {
		reason = "stop"
	}
	s.res.FinishReason = reason
	s.res.StopReason = stopReason
	s.res.CompletionTokens = len(s.committed)
	if mut == MutUsageLastAttempt && len(s.attempts) > 0 {
		s.res.CompletionTokens = s.attempts[len(s.attempts)-1].tokens
	}
}

// start dispatches the next attempt.
func (s *session) start(lease Lease) (*attempt, error) {
	n := len(s.attempts) + 1
	resume := append(append([]int(nil), s.prompt...), s.committed...)
	if mut == MutResumeOffByOne && len(s.committed) > 0 {
		resume = resume[:len(resume)-1]
	}
	maxTok := s.remaining()
	if mut == MutMaxTokensUnreduced {
		maxTok = s.req.MaxTokens
	}
	if mut == MutStopPerAttempt && n > 1 {
		if out := s.stop.Flush(); out != "" {
			s.deliver(out, nil)
		}
		s.stop = NewStopMatcher(s.req.Stops, s.req.IncludeStop)
	}
	id := s.req.ID + "-a" + strconv.Itoa(n)
	body, err := s.req.Rendered.GenerateBody(upstream.Attempt{
		RequestID:  id,
		TokenIDs:   resume,
		MaxTokens:  maxTok,
		MinTokens:  max(0, s.req.MinTokens-len(s.committed)),
		OutputMode: s.e.cfg.OutputMode,
	})
	if err != nil {
		s.fail(err, http.StatusInternalServerError)
		return nil, err
	}
	actx, cancel := context.WithCancel(s.ctx)
	spanCtx, span := s.e.tracer.Start(s.ctx, "upstream.attempt", trace.WithAttributes(
		attribute.Int("parity.attempt", n),
		attribute.String("parity.replica", lease.Name()),
		attribute.Int("parity.resume_at", len(s.committed)),
		attribute.Int("parity.prompt_tokens", len(resume)),
	))
	a := &attempt{
		n: n, lease: lease, engineID: upstream.EngineRequestID(id),
		ctx: actx, cancel: cancel, abandoned: make(chan struct{}),
		span: span, startAt: len(s.committed),
	}
	s.attempts = append(s.attempts, a)
	s.e.obs.Attempt(lease.Name())
	if n > 1 {
		prev := s.attempts[n-2]
		s.snk.Note(Note{Attempt: n, Replica: lease.Name(), From: prev.lease.Name(), Reason: s.res.Attempts[n-2].End, Committed: len(s.committed)})
	}
	reprefill := 0
	if n > 1 {
		reprefill = len(resume)
		s.res.ReprefillTokens += reprefill
	}
	s.res.Attempts = append(s.res.Attempts, AttemptInfo{N: n, Replica: lease.Name(), StartAt: len(s.committed), Reprefill: reprefill})

	if n > 1 && len(s.committed) > 0 && s.e.cfg.OutputMode == "text" && s.e.cfg.VerifySplice && mut != MutNaiveText {
		a.verify = make(chan verdict, 1)
		committed := slices.Clone(s.committed)
		sent := s.text.String()
		s.e.bg.Go(func() {
			d, err := s.visible(a, committed, sent, true)
			a.verify <- verdict{decoded: d, err: err}
		})
	}

	hdr := http.Header{}
	for k, v := range s.req.Header {
		hdr[k] = v
	}
	hdr.Set("X-Request-Id", id)
	hdr.Set("X-Parity-Attempt", strconv.Itoa(n))
	injectTrace(spanCtx, hdr)

	watchdog := time.AfterFunc(s.e.cfg.FirstTokenTimeout, func() {
		a.stalled.Store(true)
		a.cancel()
	})
	stream, err := s.e.up.Generate(actx, lease.URL(), body, hdr)
	if err != nil {
		watchdog.Stop()
		if s.ctx.Err() != nil {
			s.gone(a)
			return nil, err
		}
		if a.stalled.Load() {
			s.failover(a, "stall", errStall)
			return nil, errStall
		}
		var ue *upstream.Error
		if !errors.As(err, &ue) {
			ue = &upstream.Error{Kind: upstream.KindConnect, Err: err}
		}
		reason := "connect"
		if ue.Kind == upstream.KindStatus {
			reason = "5xx"
		}
		if !ue.Retryable() {
			s.endAttempt(a, reason)
			s.fail(ue, ue.Status)
			return nil, err
		}
		s.failover(a, reason, ue)
		return nil, err
	}
	s.e.inflight.Add(1)
	go s.read(a, stream, watchdog)
	return a, nil
}

// read pumps one attempt's chunks into the session. The watchdog cancels the
// stream when the first token or a later event does not arrive in time. After
// the first token it does not run while the session is busy, so a slow client
// cannot cause a false stall.
func (s *session) read(a *attempt, st *upstream.Stream, watchdog *time.Timer) {
	defer s.e.inflight.Add(-1)
	defer st.Close()
	defer watchdog.Stop()
	first := true
	for {
		if !first {
			watchdog.Reset(a.lease.StallTimeout())
		}
		ch, err := st.Next()
		if ch != nil && len(ch.Choices) > 0 && len(ch.Choices[0].TokenIDs) > 0 {
			first = false
		}
		if !first || err != nil {
			watchdog.Stop()
		}
		if err != nil && a.stalled.Load() {
			err = errStall
		}
		ev := event{attempt: a.n, chunk: ch, err: err, at: time.Now()}
		if mut == MutNoFence {
			select {
			case s.events <- ev:
			case <-time.After(5 * time.Second):
				return
			}
		} else {
			select {
			case s.events <- ev:
			case <-a.abandoned:
				if err == nil {
					watchdog.Reset(s.e.cfg.AbortTimeout)
					st.Drain()
				}
				return
			}
		}
		if err != nil {
			if errors.Is(err, upstream.ErrDone) {
				st.Drain()
			}
			return
		}
	}
}

var errStall = errors.New("stall: no token in time")

// consume handles one attempt until the request finishes or the attempt
// fails. It returns true when the request is complete.
func (s *session) consume(a *attempt) bool {
	var drainTimer <-chan time.Time
	draining := a.lease.Draining()
	for {
		select {
		case <-s.ctx.Done():
			s.gone(a)
			return true
		case <-draining:
			draining = nil
			drainTimer = time.After(s.e.cfg.DrainGrace)
		case <-drainTimer:
			if s.canMove() {
				return s.failover(a, "drain", errors.New("replica is draining"))
			}
			drainTimer = time.After(s.e.cfg.DrainGrace)
		case ev := <-s.events:
			if ev.attempt != a.n && mut != MutNoFence {
				s.e.obs.Fenced()
				continue
			}
			if ev.err != nil {
				if errors.Is(ev.err, upstream.ErrDone) {
					// [DONE] without a finish_reason: the stream ended early.
					return s.failover(a, "eof", ev.err)
				}
				return s.failover(a, reasonOf(ev.err), ev.err)
			}
			if done, next := s.handle(a, ev); next {
				return done
			}
		}
	}
}

// canMove reports whether a stream on a draining replica has budget left and
// somewhere to go. If not it stays, because the replica may still finish it.
func (s *session) canMove() bool {
	used, limit := s.splices, s.e.cfg.MaxSplices
	if len(s.committed) == 0 {
		used, limit = s.retries, s.e.cfg.MaxRetries
	}
	if used >= limit || s.pinned && len(s.committed) > 0 || s.remaining() <= 0 {
		return false
	}
	ctx, cancel := context.WithCancel(s.ctx)
	cancel()
	l, err := s.e.picker.Pick(ctx, s.failed)
	if err != nil {
		return false
	}
	l.Release()
	return true
}

func reasonOf(err error) string {
	if errors.Is(err, errStall) {
		return "stall"
	}
	var ue *upstream.Error
	if errors.As(err, &ue) {
		switch ue.Kind {
		case upstream.KindEvent:
			return "error_event"
		case upstream.KindTruncated:
			return "reset"
		case upstream.KindEOF:
			return "eof"
		case upstream.KindReset, upstream.KindConnect:
			return "reset"
		case upstream.KindStatus:
			return "5xx"
		}
	}
	return "reset"
}

// ended reports whether a finish reason means the answer is complete.
// "repetition" comes from vLLM's repetition_detection.
func ended(finish string) bool {
	return finish == "stop" || finish == "length" || finish == "repetition"
}

// handle processes one chunk. next is true when consume should return.
func (s *session) handle(a *attempt, ev event) (done, next bool) {
	ch := ev.chunk
	if len(ch.Choices) == 0 {
		return false, false
	}
	c := ch.Choices[0]
	ids := c.TokenIDs
	if len(ids) > 0 {
		if !a.lastAt.IsZero() {
			gap := ev.at.Sub(a.lastAt)
			a.lease.ObserveGap(gap)
			s.e.obs.InterToken(gap)
		} else if a.n == 1 {
			s.e.obs.FirstToken(ev.at.Sub(s.started))
		}
		if a.firstAt.IsZero() {
			a.firstAt = ev.at
		}
		a.lastAt = ev.at
	}
	if n := len(s.tentative) + len(ids); n > s.remaining() {
		return s.failover(a, "overrun", fmt.Errorf("replica sent %d tokens with %d left", n, s.remaining())), true
	}
	text := ""
	if s.e.cfg.OutputMode == "tokens" {
		text = placeholder(ids)
	} else if c.Text != nil {
		text = *c.Text
	}
	finish := ""
	if c.FinishReason != nil {
		finish = *c.FinishReason
	}
	final := ended(finish)
	if a.verify != nil && (len(ids) > 0 || text != "" || final) {
		v := <-a.verify
		a.verify = nil
		if err := s.applyVerdict(a, v); err != nil {
			return s.failover(a, "verify", err), true
		}
		if s.over(a) {
			return true, true
		}
	}
	if a.cut != nil && (text != "" || final) {
		var err error
		if text, err = s.repairCut(a, ids, text, finish); err != nil {
			return s.failover(a, "verify", err), true
		}
	}
	s.accept(a, ids, text, final)
	if s.over(a) {
		return true, true
	}
	switch {
	case finish == "":
		return false, false
	case final:
		var sr any
		if len(c.StopReason) > 0 && string(c.StopReason) != "null" {
			sr = rawToAny(c.StopReason)
		}
		s.endAttempt(a, finish)
		s.finish(finish, sr)
		return true, true
	default:
		// "abort" or "error" that the gateway did not ask for: the engine
		// gave up on the request, so move it.
		return s.failover(a, "engine_"+finish, fmt.Errorf("engine finished with %q", finish)), true
	}
}

// over ends the attempt if the output just sent completed a stop string or
// could not be sent.
func (s *session) over(a *attempt) bool {
	end := "stop_string"
	if s.res.Err != nil {
		end = "client_cancel"
	} else if s.res.FinishReason == "" {
		return false
	}
	s.endAttempt(a, end)
	s.abortAsync(a, end)
	return true
}

// accept applies the commit rule. vLLM releases text only at token boundaries
// where the decoded string is complete, so a token whose chunk carries text is
// fully reflected in the text sent. A token whose chunk has no text may be the
// first part of a character, so it stays tentative and is not part of a resume
// prompt. Only a stream that ended normally (final) makes it count.
func (s *session) accept(a *attempt, ids []int, text string, final bool) {
	s.tentative = append(s.tentative, ids...)
	if text == "" && !final && mut != MutNaiveText && s.e.cfg.OutputMode == "text" {
		return
	}
	newIDs := s.tentative
	s.tentative = nil
	s.committed = append(s.committed, newIDs...)
	a.tokens += len(newIDs)
	s.emit(text, newIDs)
}

// emit runs text through the stop matcher and on to the client. Stop strings
// count after min_tokens.
func (s *session) emit(text string, ids []int) {
	s.text.WriteString(text)
	if n := s.req.MinTokens; n > 0 && len(s.committed) <= n {
		s.deliver(s.stop.Skip(text), ids)
		return
	}
	out, matched, stop := s.stop.Feed(text)
	s.deliver(out, ids)
	if matched {
		s.finish("stop-string", stop)
	}
}

func (s *session) deliver(text string, ids []int) {
	if text == "" && len(ids) == 0 {
		return
	}
	if s.resumeGap && text != "" {
		s.resumeGap = false
		s.e.obs.Resume(time.Since(s.failAt), s.res.ReprefillTokens)
	}
	s.lastSendAt = time.Now()
	if err := s.snk.Delta(text, ids); err != nil {
		s.fail(ErrClientGone, 499)
	}
}

func (s *session) endAttempt(a *attempt, end string) {
	for i := range s.res.Attempts {
		if s.res.Attempts[i].N == a.n {
			s.res.Attempts[i].Tokens = a.tokens
			s.res.Attempts[i].End = end
		}
	}
	a.span.SetAttributes(attribute.String("parity.end", end), attribute.Int("parity.tokens", a.tokens))
	if !ended(end) && end != "stop_string" {
		a.span.SetStatus(codes.Error, end)
	}
	a.span.End()
	if mut == MutNoFence {
		return
	}
	if ended(end) {
		a.release()
		return
	}
	a.abandon()
}

// failover ends attempt a after a failure and decides whether to go on.
// It returns true when the request is over.
func (s *session) failover(a *attempt, reason string, cause error) bool {
	if s.ctx.Err() != nil {
		s.gone(a)
		return true
	}
	s.endAttempt(a, reason)
	switch reason {
	case "stall", "drain":
		s.abortSync(a, reason)
	case "reset", "eof", "overrun", "verify":
		s.abortAsync(a, reason)
	}
	if reason != "drain" {
		a.lease.Fail(reason)
	}
	if s.remaining() <= 0 {
		// Every token is out, but whether the last one was a stop token
		// or the limit is unknown, so there is no honest finish reason.
		s.fail(fmt.Errorf("stream failed at the token limit: %w", cause), http.StatusBadGateway)
		return true
	}
	return !s.recordFailure(a, reason, cause)
}

// recordFailure counts a failed attempt against the retry or splice budget
// and returns false when the budget is spent.
func (s *session) recordFailure(a *attempt, reason string, cause error) bool {
	s.failed = append(s.failed, a.lease.Name())
	s.tentative = nil
	s.failAt = time.Now()
	if !a.lastAt.IsZero() {
		s.failAt = a.lastAt
	}
	if !s.lastSendAt.IsZero() {
		s.failAt = s.lastSendAt
	}
	a.span.AddEvent("failure", trace.WithAttributes(attribute.String("parity.reason", reason)))
	if len(s.committed) == 0 {
		s.retries++
		s.e.obs.Retry(reason)
		if s.retries > s.e.cfg.MaxRetries {
			s.fail(fmt.Errorf("gave up after %d attempts: %v", len(s.attempts), cause), http.StatusBadGateway)
			return false
		}
		return true
	}
	if s.pinned {
		s.fail(fmt.Errorf("a structured output cannot continue on another replica: %w", cause), http.StatusBadGateway)
		return false
	}
	s.splices++
	s.res.Failovers++
	s.e.obs.Failover(reason)
	if s.splices > s.e.cfg.MaxSplices {
		s.fail(fmt.Errorf("gave up after %d failovers: %v", s.splices-1, cause), http.StatusBadGateway)
		return false
	}
	s.resumeGap = true
	trace.SpanFromContext(s.ctx).AddEvent("splice", trace.WithAttributes(
		attribute.String("parity.reason", reason),
		attribute.String("parity.from", a.lease.Name()),
		attribute.Int("parity.committed", len(s.committed)),
	))
	return true
}

func (s *session) abortSync(a *attempt, why string) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(s.ctx), s.e.cfg.AbortTimeout)
	defer cancel()
	if err := s.e.up.Abort(ctx, a.lease.URL(), a.engineID); err != nil {
		s.e.obs.Aborted("error")
		return
	}
	s.e.obs.Aborted("ok")
}

func (s *session) abortAsync(a *attempt, why string) {
	s.e.bg.Go(func() { s.abortSync(a, why) })
}

// A name in a batch decode is only a candidate. Check the token itself
// before removing it, then decode again so bytes on either side can join.
var special = regexp.MustCompile(`<[^<>\s]+>|\[[^\[\]\s]+\]`)

func (s *session) visible(a *attempt, ids []int, observed string, boundary bool) (string, error) {
	d, err := s.decodeOutput(a, ids)
	skip, set := s.req.Rendered.Bool("skip_special_tokens")
	if err != nil || set && !skip || !special.MatchString(d) || d == observed {
		return d, err
	}
	if a.names == nil {
		a.names = make(map[int]string)
	}
	var kept []int
	for i, id := range ids {
		name, ok := a.names[id]
		if !ok {
			one, err := s.e.up.Detokenize(a.ctx, a.lease.URL(), s.req.Model, []int{id})
			if err != nil {
				return "", err
			}
			if one != "" && special.FindString(one) == one {
				name = one
			}
			a.names[id] = name
		}
		if name == "" || !boundary && a.cut.chars > 0 && strings.Contains(observed, name) {
			kept = append(kept, id)
			continue
		}
		if boundary || a.cut.chars == 0 {
			// A trailing name might instead be delayed literal text. A
			// replacement immediately before it may hide a split character.
			before, err := s.decodeOutput(a, kept)
			if err != nil {
				return "", err
			}
			if strings.HasPrefix(observed, before+name) {
				kept = append(kept, id)
				continue
			}
			if boundary && strings.HasPrefix(before, observed) && !endsInside(before) {
				return "", fmt.Errorf("ambiguous held token at %d", i)
			}
		}
	}
	if len(kept) == len(ids) {
		return d, nil
	}
	// A slow decoder may have swallowed an entire literal name. If the
	// unfiltered decode also explains the stream, neither reading is safe.
	if !boundary && a.cut.chars > 0 {
		if want, ok := strings.CutPrefix(d, a.cut.sent); ok && slices.Contains(a.cut.readings(want), want) {
			return "", errors.New("ambiguous special token after split character")
		}
	}
	return s.decodeOutput(a, kept)
}

func judge(decoded, sent string) verdict {
	rest, ok := strings.CutPrefix(decoded, sent)
	if endsInside(decoded) {
		if !ok {
			return verdict{cut: 1, conflict: true}
		}
		return verdict{cut: max(1, utf8.RuneCountInString(rest))}
	}
	if !ok {
		return verdict{conflict: true}
	}
	return verdict{missing: rest}
}

func (s *session) applyVerdict(a *attempt, v verdict) error {
	sent := s.text.String()
	d := v.decoded
	if v.err != nil {
		s.e.obs.Reconciled("verify_error")
		return fmt.Errorf("could not check the resume point: %w", v.err)
	}
	v = judge(d, sent)
	if v.conflict {
		s.e.obs.Reconciled("conflict")
		if d == "" || v.cut > 0 || strings.ReplaceAll(sent, " .", ".") != d {
			s.e.obs.Violation("text_conflict")
			return errors.New("resume point does not match committed text")
		}
	}
	if v.cut > 0 {
		s.e.obs.Reconciled("mid_char")
	}
	if v.missing != "" {
		s.e.obs.Reconciled("missing_suffix")
		if mut != MutNoMissingSuffix {
			s.emit(v.missing, nil)
		}
	}
	a.cut = &cut{base: d, chars: v.cut, sent: s.text.String()}
	return nil
}

// Compare every resumed emission, including an empty finish. The engine
// can lag the decode until the finish, but can never get ahead of it.
func (s *session) repairCut(a *attempt, ids []int, text, finish string) (string, error) {
	c := a.cut
	c.raw += text
	final := ended(finish)
	all := slices.Concat(s.committed, s.tentative, ids)
	if finish == "stop" && !s.req.IncludeStop && len(ids) > 0 {
		all = all[:len(all)-1]
	}
	decoded, err := s.wholeText(a, all)
	if err != nil {
		s.e.obs.Reconciled("verify_error")
		return "", err
	}
	since := s.text.String()[len(c.sent):]
	var fits []string
	if c.chars == 0 {
		if want, ok := strings.CutPrefix(decoded, c.base); ok && strings.HasPrefix(want, c.raw) && (!final || c.raw == want) {
			fits = []string{c.raw}
		}
	} else if want, ok := strings.CutPrefix(decoded, c.sent); ok {
		for _, r := range c.readings(want) {
			if strings.HasPrefix(r, since) && (!final || r == want) && !slices.Contains(fits, r) {
				fits = append(fits, r)
			}
		}
	}
	if len(fits) == 0 {
		s.e.obs.Violation("text_conflict")
		return "", errors.New("resumed text does not match its tokens")
	}
	out := fits[0]
	for _, r := range fits[1:] {
		for !strings.HasPrefix(r, out) {
			_, n := utf8.DecodeLastRuneInString(out)
			out = out[:len(out)-n]
		}
	}
	return out[len(since):], nil
}

// readings returns the parts of want, the decoded text after a resume, that the
// replica's text can stand for. vLLM's fast detokenizer sends the whole prompt
// first. The slow one leaves out what the prompt has after the text sent.
func (c *cut) readings(want string) (out []string) {
	chars := 0
	for i := range want + "." {
		if chars <= c.chars && strings.HasPrefix(want[i:], c.raw) {
			out = append(out, want[:i+len(c.raw)])
		}
		if before, ok := strings.CutSuffix(c.raw, want[:i]); ok && i > 0 && strings.HasSuffix(before, c.sent) {
			out = append(out, want[:i])
		}
		chars++
	}
	return out
}

// wholeText decodes the tokens up to the last one that ends a character, which
// is how far vLLM sends text. The limit only bounds the calls: one to three are
// normal.
func (s *session) wholeText(a *attempt, ids []int) (string, error) {
	const limit = 32
	for n := len(ids); n > 0; n-- {
		if len(ids)-n == limit {
			return "", fmt.Errorf("the last %d tokens end inside a character", limit)
		}
		d, err := s.visible(a, ids[:n], a.cut.sent+a.cut.raw, false)
		if err != nil || !endsInside(d) {
			return d, err
		}
	}
	return "", nil
}

// endsInside reports whether a decoded text stops inside a character.
func endsInside(s string) bool { return strings.HasSuffix(s, "\uFFFD") }

// decodeOutput detokenizes output tokens in the context of the prompt's
// tail, so tokenizers that drop a leading space at the start of a sequence
// decode the same way they do mid-stream.
func (s *session) decodeOutput(a *attempt, out []int) (string, error) {
	ptail := s.prompt[len(s.prompt)-min(4, len(s.prompt)):]
	ctx, l := a.ctx, a.lease
	pt := a.ptailText
	if pt == nil {
		t, err := s.e.up.Detokenize(ctx, l.URL(), s.req.Model, ptail)
		if err != nil {
			return "", err
		}
		pt = &t
		a.ptailText = pt
	}
	full, err := s.e.up.Detokenize(ctx, l.URL(), s.req.Model, append(append([]int(nil), ptail...), out...))
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(full, *pt) && !strings.Contains(*pt, "\uFFFD") {
		return full[len(*pt):], nil
	}
	return s.e.up.Detokenize(ctx, l.URL(), s.req.Model, out)
}

// placeholder renders tokens as text for engines that return token IDs
// only, in vLLM's "token_id:N" form.
func placeholder(ids []int) string {
	var b strings.Builder
	for _, id := range ids {
		b.WriteString("token_id:")
		b.WriteString(strconv.Itoa(id))
		b.WriteByte(' ')
	}
	return b.String()
}

func rawToAny(b []byte) any {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return string(b)
	}
	if f, ok := v.(float64); ok && f == float64(int64(f)) {
		return int64(f)
	}
	return v
}

func injectTrace(ctx context.Context, h http.Header) {
	propagation.TraceContext{}.Inject(ctx, propagation.HeaderCarrier(h))
}
