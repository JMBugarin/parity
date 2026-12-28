package gateway

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/splice"
)

func wantCount(t *testing.T, g *Gateway, outcome string, code int) {
	t.Helper()
	w := httptest.NewRecorder()
	g.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	line := fmt.Sprintf("parity_requests_total{code=%q,outcome=%q} 1\n", strconv.Itoa(code), outcome)
	if !strings.Contains(w.Body.String(), line) {
		t.Errorf("no metric %s", strings.TrimSpace(line))
	}
}

func TestDebugNotes(t *testing.T) {
	for _, recovers := range []bool{false, true} {
		got := ask(serve(t, Config{}, splice.Config{MaxRetries: 2}, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, r *http.Request) {
			if !recovers || r.Header.Get("X-Parity-Attempt") != "3" {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			sendChunk(w, []int{2}, "a", "length")
		}}), "X-Parity-Debug", "1")
		if !recovers {
			if got.Status != http.StatusBadGateway {
				t.Errorf("a note was sent before the outcome was known: status %d", got.Status)
			}
			continue
		}
		if len(got.Notes) != 2 || !strings.Contains(got.Notes[0], "attempt=2") || !strings.Contains(got.Notes[1], "attempt=3") {
			t.Errorf("notes %q", got.Notes)
		}
	}
}

func TestRequestDeadline(t *testing.T) {
	for _, mode := range []string{"splice", "passthrough"} {
		for _, afterOutput := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s output=%v", mode, afterOutput), func(t *testing.T) {
				g := serve(t, Config{Mode: mode, RequestTimeout: 100 * time.Millisecond}, splice.Config{}, replica{
					rendered: upTo(5),
					generate: func(w http.ResponseWriter, r *http.Request) {
						if afterOutput && mode == "splice" {
							sendChunk(w, []int{2}, "a", "")
						} else if afterOutput {
							w.Header().Set("Content-Type", "text/event-stream")
							_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n")
							_ = http.NewResponseController(w).Flush()
						}
						<-r.Context().Done()
					},
				})
				start := time.Now()
				got := ask(g)
				if time.Since(start) > 250*time.Millisecond {
					t.Fatal("request exceeded budget")
				}
				wantCount(t, g, "error", http.StatusGatewayTimeout)
				if !afterOutput {
					if got.Status != http.StatusGatewayTimeout {
						t.Fatalf("status %d", got.Status)
					}
					return
				}
				if got.Text != "a" || got.Error == "" || !got.Done || got.Finish != "" {
					t.Fatalf("text %q error %q done %v finish %q", got.Text, got.Error, got.Done, got.Finish)
				}
			})
		}
	}
}

type readDeadlineWriter struct {
	http.ResponseWriter
	deadline time.Time
}

func (w *readDeadlineWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }
func (w *readDeadlineWriter) SetReadDeadline(d time.Time) error {
	w.deadline = d
	return http.NewResponseController(w.ResponseWriter).SetReadDeadline(d)
}

func TestDeadlineEndsWithItsRequest(t *testing.T) {
	const budget = 100 * time.Millisecond
	g := serve(t, Config{RequestTimeout: budget}, splice.Config{}, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, _ *http.Request) {
		sendChunk(w, []int{2}, "a", "length")
	}})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		tracked := &readDeadlineWriter{ResponseWriter: w}
		g.ServeHTTP(tracked, r)
		if !tracked.deadline.IsZero() {
			t.Error("upload deadline still set")
		}
		_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(time.Second))
		// Keep the handler active while the server watches for a disconnect.
		select {
		case <-r.Context().Done():
			t.Error("completed upload timed out during response")
		case <-time.After(budget * 3 / 2):
		}
	}))
	defer srv.Close()
	var conns atomic.Int32
	client := &http.Client{Transport: &http.Transport{Dial: func(network, addr string) (net.Conn, error) {
		conns.Add(1)
		return net.Dial(network, addr)
	}}}
	defer client.CloseIdleConnections()
	for range 2 {
		resp, err := client.Post(srv.URL+chatPath, "application/json", strings.NewReader(streamBody))
		if err != nil {
			t.Fatal(err)
		}
		got := checker.Read(resp, time.Now())
		resp.Body.Close()
		if got.Finish != "length" || !got.Done {
			t.Fatalf("status %d finish %q malformed %v", got.Status, got.Finish, got.Malformed)
		}

	}
	if n := conns.Load(); n != 1 {
		t.Fatalf("the second request used a new connection (%d)", n)
	}
}

func TestBadBodies(t *testing.T) {
	g := serve(t, Config{MaxBodyBytes: 64}, splice.Config{}, replica{})
	for body, code := range map[string]int{
		"":          http.StatusBadRequest,
		"null":      http.StatusBadRequest,
		"[]":        http.StatusBadRequest,
		`{"n":"x"}`: http.StatusBadRequest,
		`{"x":"` + strings.Repeat("a", 64) + `"}`: http.StatusRequestEntityTooLarge,
	} {
		w := httptest.NewRecorder()
		g.ServeHTTP(w, httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(body)))
		if w.Code != code || !json.Valid(w.Body.Bytes()) {
			t.Errorf("%.12q: got %d %s", body, w.Code, w.Body)
		}
	}
}

func TestSlowBodyTimesOut(t *testing.T) {
	g := serve(t, Config{RequestTimeout: 100 * time.Millisecond}, splice.Config{}, replica{})
	srv := httptest.NewServer(g)
	defer srv.Close()
	conn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(3 * time.Second))
	_, _ = fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\n{", chatPath)
	reply := make([]byte, 64)
	n, err := conn.Read(reply)
	if !strings.HasPrefix(string(reply[:n]), "HTTP/1.1 408 ") {
		t.Fatalf("got %q, %v", reply[:n], err)
	}
}

type oneConn struct {
	net.Listener
	conns chan net.Conn
}

func (l oneConn) Accept() (net.Conn, error) {
	if c, ok := <-l.conns; ok {
		return c, nil
	}
	return nil, net.ErrClosed
}

func TestClientThatNeverReads(t *testing.T) {
	g := serve(t, Config{RequestTimeout: 100 * time.Millisecond}, splice.Config{}, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, _ *http.Request) {
		sendChunk(w, []int{2}, strings.Repeat("x", 32<<10), "length")
	}})
	server, client := net.Pipe()
	defer client.Close()
	conns := make(chan net.Conn, 1)
	conns <- server
	close(conns)
	returned := make(chan struct{})
	srv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(returned)
		g.ServeHTTP(w, r)
	})}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	_ = srv.Serve(oneConn{ln, conns})
	_, _ = fmt.Fprintf(client, "POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n%s", chatPath, len(streamBody), streamBody)
	select {
	case <-returned:
	case <-time.After(3 * time.Second):
		t.Fatal("the handler is still writing")
	}
}

func TestRepeatedRequestIDs(t *testing.T) {
	seen := make(chan string, 2)
	g := serve(t, Config{}, splice.Config{}, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, r *http.Request) {
		seen <- r.Header.Get("X-Request-Id")
		sendChunk(w, []int{2}, "a", "length")
	}})
	ask(g, "X-Request-Id", "same")
	ask(g, "X-Request-Id", "same")
	a, b := <-seen, <-seen
	if a == b || !strings.HasPrefix(a, "same-") || !strings.HasPrefix(b, "same-") {
		t.Fatalf("replica saw %q and %q", a, b)
	}
}

func TestModels(t *testing.T) {
	get := func(g *Gateway) int {
		w := httptest.NewRecorder()
		g.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
		return w.Code
	}
	slow := func(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() }
	cfg := Config{RequestTimeout: 100 * time.Millisecond}
	if code := get(serve(t, cfg, splice.Config{}, replica{generate: slow})); code != http.StatusGatewayTimeout {
		t.Errorf("slow replica: %d", code)
	}
	if code := get(serve(t, cfg, splice.Config{}, replica{generate: func(http.ResponseWriter, *http.Request) {}})); code != http.StatusOK {
		t.Errorf("working replica: %d", code)
	}
	empty := serve(t, cfg, splice.Config{PickWait: 20 * time.Millisecond}, replica{})
	empty.pool.Update(nil)
	start := time.Now()
	if code := get(empty); code != http.StatusServiceUnavailable {
		t.Errorf("no replica: %d", code)
	}
	if time.Since(start) > 70*time.Millisecond {
		t.Fatal("pick exceeded budget")
	}
}

func TestPassthroughEndings(t *testing.T) {
	const (
		text   = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"
		stop   = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
		abort  = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"abort\"}]}\n\n"
		failed = "data: {\"error\":{\"message\":\"engine died\"}}\n\n"
		done   = "data: [DONE]\n\n"
	)
	for _, c := range []struct{ name, stream, message string }{
		{"finished", text + stop + done, ""},
		{"only done", done, "upstream stream ended early"},
		{"no finish", text + done, "upstream stream ended early"},
		{"no done", text + stop, "upstream stream ended early"},
		{"aborted", text + abort + done, "upstream stream ended early"},
		{"reported error", text + failed + done, "engine died"},
	} {
		t.Run(c.name, func(t *testing.T) {
			g := serve(t, Config{Mode: "passthrough"}, splice.Config{}, replica{generate: func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, c.stream)
			}})
			got := ask(g)
			if got.Error != c.message || !got.Done || len(got.Malformed) > 0 {
				t.Fatalf("error %q done %v malformed %v", got.Error, got.Done, got.Malformed)
			}
			if c.message == "" {
				wantCount(t, g, "ok", http.StatusOK)
			} else {
				wantCount(t, g, "error", http.StatusBadGateway)
			}
		})
	}
}
func TestExtraBody(t *testing.T) {
	g := serve(t, Config{RequestTimeout: 100 * time.Millisecond}, splice.Config{}, replica{generate: func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, strings.Repeat("x", 32768)) }})
	done := make(chan struct{})
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { defer close(done); g.ServeHTTP(w, r) }))
	defer s.Close()
	c, _ := net.Dial("tcp", s.Listener.Addr().String())
	defer c.Close()
	fmt.Fprint(c, "GET /v1/models HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\n{")
	select {
	case <-done:
	case <-time.After(450 * time.Millisecond):
		t.Error("still active")
	}
}
func TestExtraPass(t *testing.T) {
	for _, bad := range []string{`{"choices":[{"finish_reason":"bogus"}]}`, `{"choices":[{"finish_reason":"stop"}]}` + "\n\ndata: " + `{"choices":[{"delta":{"content":"x"}}]}`} {
		g := serve(t, Config{Mode: "passthrough"}, splice.Config{}, replica{generate: func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", bad)
		}})
		x := ask(g)
		wantCount(t, g, "error", 502)
		if x.Error == "" || !x.Done || len(x.Malformed) > 0 {
			t.Errorf("clean %q text %q malformed %v", x.Finish, x.Text, x.Malformed)
		}
	}
}
func TestExtraChecker(t *testing.T) {
	for _, f := range []string{"tool_calls", "stop"} {
		w := httptest.NewRecorder()
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"choices\":[{\"finish_reason\":%q}]}\n\n", f)
		if f == "stop" {
			io.WriteString(w, "data: {\"error\":{\"code\":500}}\n\n")
		}
		io.WriteString(w, "data: [DONE]\n\n")
		x := checker.Read(w.Result(), time.Now())
		if vs := checker.Check(x, nil, "", true); (f == "stop" && (len(vs) != 1 || vs[0].Kind != "stream_error")) || (f == "tool_calls" && len(vs) > 0) {
			t.Errorf("%s: %v", f, vs)
		}
	}
}
func TestExtraNoIDs(t *testing.T) {
	g := serve(t, Config{}, splice.Config{}, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, r *http.Request) { sendChunk(w, []int{2}, "a", "length") }})
	w := httptest.NewRecorder()
	g.ServeHTTP(w, httptest.NewRequest("POST", chatPath, strings.NewReader(`{"stream":true,"stream_options":{"include_usage":true}}`)))
	x := checker.Read(w.Result(), time.Now())
	if vs := checker.Check(x, nil, "", true); len(vs) > 0 || x.Usage == nil || x.Text != "a" {
		t.Fatal(vs)
	}
}

func TestChoiceFinishes(t *testing.T) {
	const first = `{"choices":[{"index":1,"finish_reason":"tool_calls"}]}`
	const last = `{"choices":[{"index":0,"finish_reason":"stop"}]}`
	const usage = `{"choices":[],"usage":{"completion_tokens":1}}`
	for i, events := range [][]string{{first, last, usage}, {first}, {first, first, last}, {first, last, "{"}, {first, last, `{"choices":[{"index":1,"delta":{"content":"x"}}]}`}} {
		g := serve(t, Config{Mode: "passthrough"}, splice.Config{}, replica{generate: func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, ev := range events {
				fmt.Fprintf(w, "data: %s\n\n", ev)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
		}})
		w := httptest.NewRecorder()
		g.ServeHTTP(w, httptest.NewRequest("POST", chatPath, strings.NewReader(`{"n":2,"stream":true}`)))
		body := w.Body.String()
		if !strings.HasSuffix(body, "data: [DONE]\n\n") || strings.Contains(body, `"error"`) != (i > 0) || i == 0 && !strings.Contains(body, usage) {
			t.Errorf("%d: %s", i, body)
		}
		if i == 0 {
			wantCount(t, g, "ok", 200)
		} else {
			wantCount(t, g, "error", 502)
		}
	}
}

func TestPassthroughChoiceBounds(t *testing.T) {
	for _, invalid := range []string{`{}`, `{"choices":[]}`, `{"choices":[{"index":-1,"delta":{}}]}`, `{"choices":[{"index":2,"delta":{}}]}`} {
		g := serve(t, Config{Mode: "passthrough"}, splice.Config{}, replica{generate: func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", invalid, `{"choices":[{"index":0,"finish_reason":"stop"},{"index":1,"finish_reason":"stop"}]}`)
		}})
		w := httptest.NewRecorder()
		g.ServeHTTP(w, httptest.NewRequest("POST", chatPath, strings.NewReader(`{"stream":true,"n":2}`)))
		if !strings.Contains(w.Body.String(), `"error"`) || !strings.HasSuffix(w.Body.String(), "data: [DONE]\n\n") {
			t.Errorf("accepted %s: %s", invalid, w.Body)
		}
		wantCount(t, g, "error", 502)
	}
	for _, n := range []int{0, -1} {
		g := serve(t, Config{Mode: "passthrough"}, splice.Config{}, replica{generate: func(w http.ResponseWriter, r *http.Request) { t.Error("invalid n reached upstream") }})
		w := httptest.NewRecorder()
		g.ServeHTTP(w, httptest.NewRequest("POST", chatPath, strings.NewReader(fmt.Sprintf(`{"stream":true,"n":%d}`, n))))
		if w.Code != 400 {
			t.Errorf("n=%d: %d", n, w.Code)
		}
	}
}
