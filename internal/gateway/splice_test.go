package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/obs"
	"github.com/JMBugarin/parity/internal/splice"
	"github.com/JMBugarin/parity/internal/upstream"
)

const (
	chatPath   = "/v1/chat/completions"
	streamBody = `{"stream":true,"return_token_ids":true,"stream_options":{"include_usage":true}}`
)

// replica is an engine whose answers a test writes itself.
type replica struct {
	rendered   string
	generate   http.HandlerFunc
	detokenize func(ids []int) string
}

func (e replica) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	r.Body = io.NopCloser(bytes.NewReader(body))
	switch r.URL.Path {
	case chatPath + "/render":
		_, _ = io.WriteString(w, e.rendered)
	case "/detokenize":
		if e.detokenize == nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		var in struct{ Tokens []int }
		_ = json.Unmarshal(body, &in)
		_ = json.NewEncoder(w).Encode(map[string]string{"prompt": e.detokenize(in.Tokens)})
	case "/inference/v1/abort_requests":
	default:
		e.generate(w, r)
	}
}

func upTo(n int) string {
	return fmt.Sprintf(`{"token_ids":[1],"sampling_params":{"max_tokens":%d}}`, n)
}

func serve(t *testing.T, cfg Config, sc splice.Config, e replica) *Gateway {
	t.Helper()
	srv := httptest.NewServer(e)
	pool := balance.NewPool(balance.Options{})
	pool.Update([]balance.Endpoint{{Name: "a", URL: srv.URL, Ready: true}})
	up := upstream.New(upstream.Options{})
	m := obs.NewMetrics()
	engine := splice.NewEngine(sc, up, pool, m, nil)
	t.Cleanup(func() { engine.Wait(); srv.Close() })
	return New(cfg, engine, pool, up, m, nil, nil)
}

func ask(g *Gateway, headers ...string) *checker.Transcript {
	r := httptest.NewRequest(http.MethodPost, chatPath, strings.NewReader(streamBody))
	for i := 0; i+1 < len(headers); i += 2 {
		r.Header.Set(headers[i], headers[i+1])
	}
	w := httptest.NewRecorder()
	g.ServeHTTP(w, r)
	return checker.Read(w.Result(), time.Now())
}

func sendChunk(w http.ResponseWriter, ids []int, text, finish string) {
	b, _ := json.Marshal(map[string]any{"token_ids": ids, "text": text, "finish_reason": finish})
	_, _ = fmt.Fprintf(w, "data: {\"choices\":[%s]}\n\n", b)
	_ = http.NewResponseController(w).Flush()
}

func firstAttempt(r *http.Request) bool { return r.Header.Get("X-Parity-Attempt") == "1" }

// TestRecordedPartialCharacter replays what vLLM v0.34.0 sent for a fox emoji
// made of three tokens. A resume prompt that ends inside it makes vLLM send the
// whole prompt as text.
func TestRecordedPartialCharacter(t *testing.T) {
	read := func(name string) string {
		b, err := os.ReadFile("../../docs/evidence/M0/raw/utf8-" + name)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	request := read("request.json")
	var prompt struct {
		TokenIDs []int `json:"token_ids"`
	}
	if err := json.Unmarshal([]byte(request), &prompt); err != nil {
		t.Fatal(err)
	}
	events := strings.SplitAfter(read("uninterrupted.sse"), "\n\n")
	var ids []int
	var pieces []string
	for _, ev := range events {
		var c upstream.Chunk
		data, ok := strings.CutPrefix(strings.TrimSpace(ev), "data: ")
		if !ok || json.Unmarshal([]byte(data), &c) != nil || len(c.Choices) == 0 {
			continue
		}
		ids = append(ids, c.Choices[0].TokenIDs...)
		pieces = append(pieces, *c.Choices[0].Text)
	}
	if len(ids) != len(pieces) || !slices.Equal(ids[10:14], []int{223, 11162, 99, 232}) {
		t.Fatalf("recording changed: %d ids, %d pieces", len(ids), len(pieces))
	}
	decode := func(tokens []int) string {
		n := len(tokens) - 4
		text := "tail" + strings.Join(pieces[:max(n, 0)], "")
		if n == 12 || n == 13 {
			text += "\uFFFD"
		}
		return text
	}
	for _, cut := range []int{11, 12, 13} {
		for _, grouped := range []bool{false, true} {
			for _, decodes := range []bool{true, false} {
				t.Run(fmt.Sprintf("cut=%d grouped=%v decodes=%v", cut, grouped, decodes), func(t *testing.T) {
					e := replica{rendered: request, generate: func(w http.ResponseWriter, r *http.Request) {
						if firstAttempt(r) {
							if grouped {
								_, _ = io.WriteString(w, strings.Join(events[:10], ""))
								sendChunk(w, ids[10:cut], pieces[10], "")
							} else {
								_, _ = io.WriteString(w, strings.Join(events[:cut], ""))
							}
							sendChunk(w, nil, "", "abort")
							return
						}
						var in struct {
							TokenIDs []int `json:"token_ids"`
						}
						_ = json.NewDecoder(r.Body).Decode(&in)
						_, _ = io.WriteString(w, read(fmt.Sprintf("resume-k%d.sse", len(in.TokenIDs)-len(prompt.TokenIDs))))
					}}
					if decodes {
						e.detokenize = decode
					}
					got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, e))
					if strings.Contains(got.Text, "Reply with only") {
						t.Fatalf("the prompt reached the client: %q", got.Text)
					}
					if !decodes {
						if got.Error == "" || got.Finish != "" || got.Text != strings.Join(pieces[:11], "") {
							t.Fatalf("want an error after the first 11 tokens, got %q finish %q error %q", got.Text, got.Finish, got.Error)
						}
						return
					}
					want := &checker.Expected{Text: strings.Join(pieces, ""), IDs: ids, Finish: "stop"}
					if vs := checker.Check(got, want, "", true); len(vs) > 0 {
						t.Fatal(vs)
					}
				})
			}
		}
	}
}

func TestHeldTextComesBeforeTheFinish(t *testing.T) {
	got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
		rendered: upTo(3),
		generate: func(w http.ResponseWriter, r *http.Request) {
			if firstAttempt(r) {
				sendChunk(w, []int{2, 3}, "a", "")
				return
			}
			sendChunk(w, nil, "", "stop")
		},
		detokenize: func(ids []int) string {
			if len(ids) > 1 {
				return "Pab"
			}
			return "P"
		},
	}))
	if vs := checker.Check(got, &checker.Expected{Text: "ab", IDs: []int{2, 3}, Finish: "stop"}, "", true); len(vs) > 0 {
		t.Fatal(vs)
	}
}

func TestNoInventedFinish(t *testing.T) {
	for name, gen := range map[string]func(http.ResponseWriter){
		"error at the limit":  func(w http.ResponseWriter) { sendChunk(w, []int{2}, "a", "error") },
		"end at the limit":    func(w http.ResponseWriter) { sendChunk(w, []int{2}, "a", "") },
		"more than the limit": func(w http.ResponseWriter) { sendChunk(w, []int{2, 3}, "ab", "length") },
	} {
		t.Run(name, func(t *testing.T) {
			got := ask(serve(t, Config{}, splice.Config{MaxSplices: 2, MaxRetries: 2}, replica{
				rendered: upTo(1), generate: func(w http.ResponseWriter, _ *http.Request) { gen(w) },
			}))
			if got.Finish != "" || got.Error == "" || len(got.IDs) > 1 {
				t.Fatalf("finish %q error %q ids %v", got.Finish, got.Error, got.IDs)
			}
		})
	}
}

func TestZeroBudgetsAllowNoSecondCall(t *testing.T) {
	for _, afterOutput := range []bool{false, true} {
		var calls atomic.Int32
		got := ask(serve(t, Config{}, splice.Config{}, replica{rendered: upTo(5), generate: func(w http.ResponseWriter, _ *http.Request) {
			calls.Add(1)
			if !afterOutput {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			sendChunk(w, []int{2}, "a", "")
		}}))
		if n := calls.Load(); n != 1 || got.Error == "" {
			t.Errorf("after output %v: %d calls, error %q", afterOutput, n, got.Error)
		}
	}
}

func TestFirstTokenTimeoutCoversHeaders(t *testing.T) {
	sc := splice.Config{MaxRetries: 1, FirstTokenTimeout: 40 * time.Millisecond}
	got := ask(serve(t, Config{}, sc, replica{rendered: upTo(1), generate: func(w http.ResponseWriter, r *http.Request) {
		if firstAttempt(r) {
			select {
			case <-r.Context().Done():
			case <-time.After(5 * time.Second):
			}
			return
		}
		sendChunk(w, []int{2}, "a", "length")
	}}))
	if got.Finish != "length" || len(got.Usage.Parity.Attempts) != 2 || got.Usage.Parity.Attempts[0].End != "stall" {
		t.Fatalf("finish %q error %q usage %+v", got.Finish, got.Error, got.Usage)
	}
}
