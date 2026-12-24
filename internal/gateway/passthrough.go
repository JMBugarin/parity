package gateway

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"strconv"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	"github.com/JMBugarin/parity/internal/sse"
)

// passthrough forwards the request to one replica's own
// /v1/chat/completions and relays the SSE events as they arrive. It retries
// on another replica only before the first byte, which is what a plain
// load balancer can do; a replica dying mid-stream breaks the client stream.
func (g *Gateway) passthrough(ctx context.Context, w http.ResponseWriter, r *http.Request, body []byte, span trace.Span) {
	var failed []string
	for attempt := 0; attempt <= g.cfg.RenderRetries; attempt++ {
		l, err := g.pool.Pick(ctx, failed)
		if err != nil {
			g.reject(w, span, http.StatusServiceUnavailable, "no replica available")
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
			l.Fail("connect")
			l.Release()
			failed = append(failed, l.Name())
			if ctx.Err() != nil {
				return
			}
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
	if resp.Header.Get("Content-Type") == "" || !bytes.HasPrefix([]byte(resp.Header.Get("Content-Type")), []byte("text/event-stream")) {
		_, _ = io.Copy(w, resp.Body)
		g.metrics.Requests.WithLabelValues("ok", strconv.Itoa(resp.StatusCode)).Inc()
		return
	}
	rd := sse.NewReader(resp.Body, 0)
	sw := sse.NewWriter(w)
	done := false
	for {
		ev, err := rd.Next()
		if err != nil {
			break
		}
		if err := sw.Write(ev); err != nil {
			g.metrics.Requests.WithLabelValues("client_cancel", "499").Inc()
			return
		}
		if bytes.Equal(ev.Data, []byte("[DONE]")) {
			done = true
			break
		}
	}
	if done {
		g.metrics.Requests.WithLabelValues("ok", "200").Inc()
		return
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		g.metrics.Requests.WithLabelValues("client_cancel", "499").Inc()
		return
	}
	span.SetStatus(codes.Error, "upstream stream broke")
	g.metrics.Requests.WithLabelValues("error", "502").Inc()
	b := []byte(`{"error":{"message":"upstream stream ended early","type":"server_error","param":null,"code":502}}`)
	_ = sw.Data(b)
	_ = sw.Data([]byte("[DONE]"))
}
