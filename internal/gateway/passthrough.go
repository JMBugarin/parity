package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/sse"
)

// passthrough forwards the request to one replica's own
// /v1/chat/completions and relays the SSE events as they arrive. It retries
// on another replica only before the first byte, which is what a plain
// load balancer can do; a replica dying mid-stream breaks the client stream.
func (g *Gateway) passthrough(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte, span trace.Span) {
	var failed []string
	for attempt := 0; attempt <= g.cfg.RenderRetries; attempt++ {
		l, err := g.pick(ctx, failed)
		if err != nil {
			if !g.expired(ctx, w, span) {
				g.reject(w, span, http.StatusServiceUnavailable, "no replica available")
			}
			return
		}
		span.SetAttributes(attribute.String("parity.replica", l.Name()))
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, l.URL()+"/v1/chat/completions", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		for k, v := range g.forwardHeaders(r) {
			req.Header[k] = v
		}
		propagation.TraceContext{}.Inject(ctx, propagation.HeaderCarrier(req.Header))
		resp, err := g.passClient().Do(req)
		if err != nil || resp.StatusCode >= 500 {
			if resp != nil {
				resp.Body.Close()
			}
			if g.expired(ctx, w, span) {
				l.Release()
				return
			}
			l.Fail("connect")
			l.Release()
			failed = append(failed, l.Name())
			continue
		}
		g.relay(ctx, w, resp, span)
		l.Release()
		return
	}
	g.reject(w, span, http.StatusBadGateway, "all replicas failed")
}

func (g *Gateway) passClient() *http.Client { return &http.Client{Transport: g.passTransport} }

func (g *Gateway) relay(ctx context.Context, w http.ResponseWriter, resp *http.Response, span trace.Span) {
	defer resp.Body.Close()
	for k, v := range resp.Header {
		if k == "Content-Length" || k == "Transfer-Encoding" || k == "Connection" {
			continue
		}
		w.Header()[k] = v
	}
	w.WriteHeader(resp.StatusCode)
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		if _, err := io.Copy(w, resp.Body); err != nil {
			span.SetStatus(codes.Error, err.Error())
			g.metrics.Requests.WithLabelValues("error", "502").Inc()
			return
		}
		g.metrics.Requests.WithLabelValues("ok", strconv.Itoa(resp.StatusCode)).Inc()
		return
	}
	rd := sse.NewReader(resp.Body, 0)
	sw := sse.NewWriter(w)
	finished, failed := false, false
	for {
		ev, err := rd.Next()
		if err != nil {
			break
		}
		if bytes.Equal(ev.Data, []byte("[DONE]")) {
			if finished && !failed {
				_ = sw.Write(ev)
				g.metrics.Requests.WithLabelValues("ok", "200").Inc()
				return
			}
			break
		}
		ended, bad := ending(ev.Data)
		finished, failed = finished || ended, failed || bad
		if err := sw.Write(ev); err != nil {
			g.metrics.Requests.WithLabelValues("client_cancel", "499").Inc()
			return
		}
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		g.metrics.Requests.WithLabelValues("client_cancel", "499").Inc()
		return
	}
	code, msg := http.StatusBadGateway, "upstream stream ended early"
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		code, msg = http.StatusGatewayTimeout, splice.ErrDeadline.Error()
	}
	span.SetStatus(codes.Error, msg)
	g.metrics.Requests.WithLabelValues("error", strconv.Itoa(code)).Inc()
	if !failed {
		b, _ := json.Marshal(errorBody(code, msg))
		_ = sw.Data(b)
	}
	_ = sw.Data([]byte("[DONE]"))
}

// ending reports whether an event ends the generation normally, and whether it
// carries an error.
func ending(data []byte) (finished, failed bool) {
	var c struct {
		Choices []struct {
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Error any `json:"error"`
	}
	_ = json.Unmarshal(data, &c)
	for _, ch := range c.Choices {
		switch ch.FinishReason {
		case "", "abort", "error":
		default:
			finished = true
		}
	}
	return finished, c.Error != nil
}
