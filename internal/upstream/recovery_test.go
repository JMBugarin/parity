package upstream

import (
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestIdleTimeoutBeforeVLLM(t *testing.T) {
	if d := NewTransport(Options{}).IdleConnTimeout; d <= 0 || d >= 5*time.Second {
		t.Fatalf("idle timeout %v must expire before vLLM closes at 5s", d)
	}
}

type usedConnKey struct{}

// Prime one idle socket, then close it after reading the next POST.
// The client cannot know whether the server acted on that request.
func TestStalePostReplay(t *testing.T) {
	for _, op := range []string{"render", "derender", "abort", "generate", "generate with forwarded key", "new attempt"} {
		t.Run(op, func(t *testing.T) {
			var posts, stale atomic.Int32
			srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				used := r.Context().Value(usedConnKey{}).(*atomic.Bool)
				if r.URL.Path == "/health" {
					used.Store(true)
					return
				}
				posts.Add(1)
				if r.Header.Values("Idempotency-Key") != nil || r.Header.Values("X-Idempotency-Key") != nil {
					t.Error("replay marker sent on wire")
				}
				b, err := io.ReadAll(r.Body)
				if err != nil || len(b) == 0 {
					t.Errorf("POST body %q: %v", b, err)
				}
				if used.Load() {
					stale.Add(1)
					panic(http.ErrAbortHandler)
				}
				switch op {
				case "render":
					io.WriteString(w, `{"token_ids":[1]}`)
				case "derender":
					io.WriteString(w, `{"chunk":{"choices":[{"index":0,"text":"a"}]},"stream_state":{"prev_token_ids":[1],"prefix_offset":0,"read_offset":1}}`)
				}
			}))
			srv.Config.ConnContext = func(ctx context.Context, _ net.Conn) context.Context {
				return context.WithValue(ctx, usedConnKey{}, new(atomic.Bool))
			}
			srv.Start()
			defer srv.Close()
			c := New(Options{})
			ctx := t.Context()
			if err := c.Health(ctx, srv.URL); err != nil {
				t.Fatal(err)
			}
			var err error
			switch op {
			case "new attempt":
				s, err := c.Generate(ctx, srv.URL, []byte("{}"), http.Header{"X-Parity-Attempt": {"2"}})
				if err != nil {
					t.Fatal(err)
				}
				s.Close()
				if posts.Load() != 1 || stale.Load() != 0 {
					t.Error("new attempt used an idle socket")
				}
				return
			case "render":
				_, err = c.Render(ctx, srv.URL, []byte("{}"), nil)
			case "derender":
				_, err = c.Derender(ctx, srv.URL, DerenderRequest{IDs: []int{1}})
			case "abort":
				err = c.Abort(ctx, srv.URL, "id")
			default:
				var hdr http.Header
				if op != "generate" {
					hdr = http.Header{"Idempotency-Key": {"external"}, "X-Idempotency-Key": {"external"}}
				}
				var s *Stream
				s, err = c.Generate(ctx, srv.URL, []byte("{}"), hdr)
				if s != nil {
					s.Close()
				}
				if stale.Load() != 1 || posts.Load() != 1 || err == nil {
					t.Fatalf("generation posts=%d stale=%d err=%v", posts.Load(), stale.Load(), err)
				}
				return
			}
			if stale.Load() != 1 || posts.Load() != 2 || err != nil {
				t.Fatalf("posts=%d stale=%d err=%v", posts.Load(), stale.Load(), err)
			}
		})
	}
}
