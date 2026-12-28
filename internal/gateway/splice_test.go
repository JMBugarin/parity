package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/checker"
	"github.com/JMBugarin/parity/internal/detsim"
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
	if r.URL.Path == "/health" {
		return
	}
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
	return checker.ReadIDs(w.Result(), time.Now())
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
						if !grouped && len(in.TokenIDs)-len(prompt.TokenIDs) != 11 {
							t.Errorf("resume at %d, want 11", len(in.TokenIDs)-len(prompt.TokenIDs))
						}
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

// slowDetokenizer is detokenize_incrementally of vLLM v0.34.0. It compares
// lengths, so it drops the end of a character that began in the prompt.
func slowDetokenizer(v *detsim.Vocab, prompt []int, skip bool) func(int) string {
	tokens := slices.Clone(prompt[max(0, len(prompt)-7):])
	read := len(tokens)
	prefix := max(read-5, 0)
	return func(id int) string {
		tokens = append(tokens, id)
		before, now := []rune(v.Decode(tokens[prefix:read], skip)), []rune(v.Decode(tokens[prefix:], skip))
		if len(now) <= len(before) || now[len(now)-1] == utf8.RuneError {
			return ""
		}
		prefix, read = read, len(tokens)
		return string(now[len(before):])
	}
}

type inMemory struct{ http.Handler }

func (h inMemory) RoundTrip(r *http.Request) (*http.Response, error) {
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w.Result(), nil
}

// TestResumeInsideCharacters stops random answers twice, after random tokens
// and in chunks of random size. The tokens are random pieces of the text, so
// most of them hold parts of characters. The client must get what an
// uninterrupted replica sends. A late replica sends text some chunks after its
// tokens.
func TestResumeInsideCharacters(t *testing.T) {
	alphabets := [][]string{{"🦊"}, {"🦊", "🦊", "a"}, {"é", "日", " 🦊", "a", "\n"}}
	fast := func(v *detsim.Vocab, p []int, skip bool) func(int) string {
		return detsim.NewDecodeStream(v, p, skip, false).Step
	}
	fixed := func(v *detsim.Vocab, p []int, skip bool) func(int) string {
		return detsim.NewDecodeStream(v, p, skip, true).Step
	}
	for name, start := range map[string]func(*detsim.Vocab, []int, bool) func(int) string{
		"fast": fast, "fixed": fixed, "slow": slowDetokenizer,
		"late fast": fast, "late fixed": fixed, "late slow": slowDetokenizer,
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			v := detsim.NewVocab()
			var prompt, ids, chunk, cuts []int
			var finish string
			var delay int
			var skip bool
			var mode string
			send := func(w http.ResponseWriter, r *http.Request) {
				var in struct {
					TokenIDs []int `json:"token_ids"`
				}
				_ = json.NewDecoder(r.Body).Decode(&in)
				at, attempt := len(in.TokenIDs)-len(prompt), int(r.Header.Get("X-Parity-Attempt")[0]-'1')
				stop, step := len(ids), start(v, in.TokenIDs, skip)
				if attempt < len(cuts) {
					stop = min(at+cuts[attempt], len(ids)-1)
				}
				held := make([]string, delay)
				for i := 0; at < stop; i++ {
					end := min(at+chunk[i%len(chunk)], stop)
					text := ""
					for k := at; k < end; k++ {
						if k < len(ids)-1 || finish != "stop" {
							text += step(ids[k])
						}
					}
					held = append(held, text)
					if end == len(ids) {
						sendChunk(w, ids[at:end], strings.Join(held, ""), finish)
						return
					}
					sendChunk(w, ids[at:end], held[0], "")
					held, at = held[1:], end
				}
				if cuts[0]%2 == 0 {
					sendChunk(w, nil, "", "abort")
				}
			}
			pool := balance.NewPool(balance.Options{})
			pool.Update([]balance.Endpoint{{Name: "a", URL: "http://a", Ready: true}})
			var request string
			up := upstream.New(upstream.Options{Transport: inMemory{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/detokenize" {
					switch mode {
					case "unavailable":
						w.WriteHeader(503)
						return
					case "{}", "null", `{"prompt":""}`, `{"prompt":"different"}`:
						io.WriteString(w, mode)
						return
					}
				}
				replica{rendered: request, generate: send, detokenize: func(ids []int) string { return v.Decode(ids, false) }}.ServeHTTP(w, r)
			})}})
			engine := splice.NewEngine(splice.Config{MaxSplices: 2, MaxRetries: 2, VerifySplice: true}, up, pool, nil, nil)
			g := New(Config{}, engine, pool, up, obs.NewMetrics(), nil, nil)

			rnd := rand.New(rand.NewPCG(7, 9))
			known := v.Size()
			text := func(alphabet []string, n int) (ids []int) {
				var b []byte
				for range n {
					b = append(b, alphabet[rnd.IntN(len(alphabet))]...)
				}
				for len(b) > 0 {
					n := min(len(b), 1+rnd.IntN(5))
					ids = append(ids, v.Size())
					v.Tokens = append(v.Tokens, detsim.Token{Bytes: b[:n]})
					b = b[n:]
				}
				return ids
			}
			for _, kind := range []string{"original", "literal skip", "literal keep", "single skip", "single keep", "group skip", "group keep", "unavailable", "{}", "null", `{"prompt":""}`, `{"prompt":"different"}`} {
				mode = kind
				total, failed := 180, 0
				if mode == "original" {
					total = 900
				}
				for i := range total {
					v.Tokens = v.Tokens[:known]
					alphabet := alphabets[i%len(alphabets)]
					prompt, ids, finish = text(alphabet, 1+rnd.IntN(6)), text(alphabet, 6+rnd.IntN(12)), "stop"
					skip = !strings.HasSuffix(mode, "keep")
					if mode != "original" {
						// Insert literals at complete character boundaries. A special
						// token can also separate the bytes of a single character.
						v.Tokens = append(v.Tokens, detsim.Token{Bytes: []byte("[1]")})
						ids = append(ids, v.Size()-1)
						ids = append(ids, v.Encode("<br>List<int>")...)
						if !strings.HasPrefix(mode, "literal") {
							for j := len(ids) - 1; j > 0; j-- {
								if rnd.IntN(5) == 0 {
									ids = slices.Insert(ids, j, detsim.TokIMStart)
								}
							}
						}
					}
					switch rnd.IntN(3) {
					case 0:
						ids, finish = ids[:max(2, len(ids)-rnd.IntN(3))], "length"
					case 1:
						ids = append(ids, detsim.TokIMEnd)
					case 2: // The last token is an ordinary one from stop_token_ids.
					}
					if strings.HasPrefix(name, "late") {
						delay = 1 + rnd.IntN(3)
					}
					chunk = []int{1 + rnd.IntN(4), 1 + rnd.IntN(4), 1 + rnd.IntN(4)}
					if strings.HasPrefix(mode, "single") {
						chunk = []int{1}
					}
					cuts = []int{1 + rnd.IntN(len(ids)), 1 + rnd.IntN(len(ids))}
					b, _ := json.Marshal(map[string]any{"token_ids": prompt, "sampling_params": map[string]any{"max_tokens": len(ids), "skip_special_tokens": skip}})
					request = string(b)

					want := &checker.Expected{IDs: ids, Finish: finish}
					step := start(v, prompt, skip)
					for k, id := range ids {
						if k < len(ids)-1 || finish != "stop" {
							want.Text += step(id)
						}
					}
					got := ask(g)
					engine.Wait()
					mustFinish := mode == "original" || strings.HasSuffix(mode, "keep") || (mode == "literal skip" || mode == "single skip") && delay == 0
					if got.Error != "" && !mustFinish {
						failed++
						if mode == "literal skip" && !strings.Contains(got.Error, "ambiguous held token") {
							t.Fatalf("unexpected literal error: %s", got.Error)
						}
						if got.Finish != "" || !got.Done || len(got.Malformed) > 0 || !strings.HasPrefix(want.Text, got.Text) || len(got.IDs) > len(ids) || !slices.Equal(got.IDs, ids[:len(got.IDs)]) {
							t.Fatalf("%s %d wrong prefix: got %+v want %+v", mode, i, got, want)
						}
					} else if vs := checker.Check(got, want, "", true); len(vs) > 0 {
						t.Fatalf("%s answer %d, %d-token chunks, stopped after %d: %v", mode, i, chunk, cuts, vs)
					}
				}
				t.Logf("%s errors %d/%d (%.1f%%)", mode, failed, total, 100*float64(failed)/float64(total))
			}
		})
	}
}

// Streamed text leaves out special tokens, but /detokenize names them.
func TestSpecialTokenNearACut(t *testing.T) {
	for _, c := range []struct {
		name, prompt, all string // the decoded text at the resume and at the end
		text              string // the replica's, without the prompt
		ok                bool
	}{
		{"special after", "Pb\uFFFD", "Pb🦊<x>c", "b🦊c", true},
		{"plain text after", "Pb\uFFFD", "Pb🦊<x>c", "b🦊<x>c", true},
		{"special before", "P<x>b\uFFFD", "P<x>b🦊c", "b🦊c", true},
		{"cannot tell", "Pb\uFFFD\uFFFD\uFFFD\uFFFD", "Pb🦊<x>", "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
				rendered: upTo(5),
				generate: func(w http.ResponseWriter, r *http.Request) {
					if firstAttempt(r) {
						sendChunk(w, []int{2, 3}, "b", "")
						return
					}
					text := ""
					if c.ok {
						text = "P" + c.text
					}
					sendChunk(w, []int{4, 5, 6}, text, "length")
				},
				detokenize: func(ids []int) string {
					specialID := 5
					if c.name == "special before" {
						specialID = 2
					}
					if len(ids) == 1 && ids[0] == specialID {
						return "<x>"
					}
					if !slices.Contains(ids, specialID) {
						switch len(ids) {
						case 2:
							if specialID == 2 {
								return "Pb\uFFFD"
							}
						case 5:
							return strings.ReplaceAll(c.all, "<x>", "")
						}
					}
					return map[int]string{1: "P", 3: c.prompt, 6: c.all}[len(ids)]
				},
			}))
			if !c.ok {
				if got.Error == "" || got.Text != "b" {
					t.Fatalf("error %q, text %q", got.Error, got.Text)
				}
				return
			}
			if vs := checker.Check(got, &checker.Expected{Text: c.text, IDs: []int{2, 3, 4, 5, 6}, Finish: "length"}, "", true); len(vs) > 0 {
				t.Fatal(vs)
			}
		})
	}
}

// Each resumed emission needs one decode. Backtracking over a token sequence
// that never completes a character must also be bounded.
func TestRepairAsksForFewDecodes(t *testing.T) {
	for _, c := range []struct {
		name, text, decoded string
		most                int32
		ok                  bool
	}{
		{"whole characters", "x", "Pb🦊", 202, true},
		{"endless character", "", "Pb\uFFFD", 40, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			var calls atomic.Int32
			got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
				rendered: upTo(202),
				generate: func(w http.ResponseWriter, r *http.Request) {
					if firstAttempt(r) {
						sendChunk(w, []int{2, 3}, "b", "")
						return
					}
					text := strings.TrimPrefix(c.decoded, "Pb\uFFFD")
					for i := 4; i < 203; i++ {
						sendChunk(w, []int{i}, text, "")
						text = c.text
					}
					sendChunk(w, []int{203}, text, "length")
				},
				detokenize: func(ids []int) string {
					calls.Add(1)
					switch len(ids) {
					case 1:
						return "P"
					case 3:
						return "Pb\uFFFD"
					}
					return c.decoded + strings.Repeat(c.text, len(ids)-4)
				},
			}))
			if (got.Error == "") != c.ok || !strings.HasPrefix(got.Text, "b") || calls.Load() > c.most {
				t.Fatalf("error %q, text %q, %d calls", got.Error, got.Text, calls.Load())
			}
		})
	}
}

func TestSpecialTokenIsNotHeldText(t *testing.T) {
	got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
		rendered: upTo(4),
		generate: func(w http.ResponseWriter, r *http.Request) {
			if firstAttempt(r) {
				sendChunk(w, []int{2, 3}, "a", "")
				return
			}
			sendChunk(w, []int{4, 5}, "b", "stop")
		},
		detokenize: func(ids []int) string {
			var b strings.Builder
			for _, id := range ids {
				b.WriteString(map[int]string{1: "P", 2: "a", 3: "<|x|>", 4: "b"}[id])
			}
			return b.String()
		},
	}))
	// A delayed literal with the same spelling would have the same decode.
	if got.Text != "a" || got.Error == "" || got.Finish != "" {
		t.Fatalf("ambiguous tail: %+v", got)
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

// The count of min_tokens goes on after a splice.
func TestStopStringsCountAfterMinTokens(t *testing.T) {
	got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1}, replica{
		rendered: `{"token_ids":[1],"sampling_params":{"max_tokens":9,"min_tokens":3,"stop":["c","d"]}}`,
		generate: func(w http.ResponseWriter, r *http.Request) {
			if firstAttempt(r) {
				sendChunk(w, []int{2}, "a", "")
				return
			}
			var in struct {
				Sampling struct {
					Min int `json:"min_tokens"`
				} `json:"sampling_params"`
			}
			if err := json.NewDecoder(r.Body).Decode(&in); err != nil || in.Sampling.Min != 2 {
				t.Errorf("resumed min_tokens %d, %v", in.Sampling.Min, err)
			}
			for i, text := range []string{"b", "c", "d", "x"} {
				sendChunk(w, []int{3 + i}, text, "")
			}
		},
	}))
	if vs := checker.Check(got, &checker.Expected{Text: "abc", IDs: []int{2, 3, 4, 5}, Finish: "stop"}, "", true); len(vs) > 0 || got.StopReason != "d" {
		t.Fatal(vs, got.StopReason)
	}
}

// With include_stop_str_in_output, vLLM also sends the text of a stop token.
func TestStopTokenWithText(t *testing.T) {
	got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
		rendered: `{"token_ids":[1],"sampling_params":{"max_tokens":9,"stop_token_ids":[5],"include_stop_str_in_output":true}}`,
		generate: func(w http.ResponseWriter, r *http.Request) {
			if firstAttempt(r) {
				sendChunk(w, []int{2, 3}, "b", "")
				return
			}
			var in struct {
				SamplingParams struct {
					Include bool `json:"include_stop_str_in_output"`
				} `json:"sampling_params"`
			}
			_ = json.NewDecoder(r.Body).Decode(&in)
			text := "Pb🦊"
			if in.SamplingParams.Include {
				text += "."
			}
			sendChunk(w, []int{4, 5}, text, "stop")
		},
		detokenize: func(ids []int) string {
			return map[int]string{1: "P", 3: "Pb\uFFFD", 4: "Pb🦊", 5: "Pb🦊."}[len(ids)]
		},
	}))
	if vs := checker.Check(got, &checker.Expected{Text: "b🦊.", IDs: []int{2, 3, 4, 5}, Finish: "stop"}, "", true); len(vs) > 0 {
		t.Fatal(vs)
	}
}

// The last token of such an answer has text, unlike a stop token.
func TestRepetitionEndsTheAnswer(t *testing.T) {
	got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
		rendered: upTo(9),
		generate: func(w http.ResponseWriter, r *http.Request) {
			if firstAttempt(r) {
				sendChunk(w, []int{2, 3}, "b", "")
				return
			}
			sendChunk(w, []int{4}, "Pb🦊", "repetition")
		},
		detokenize: func(ids []int) string { return map[int]string{1: "P", 3: "Pb\uFFFD", 4: "Pb🦊"}[len(ids)] },
	}))
	if vs := checker.Check(got, &checker.Expected{Text: "b🦊", IDs: []int{2, 3, 4}, Finish: "repetition"}, "", true); len(vs) > 0 {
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

// A new engine request starts the grammar again, which would put a second
// document after the first part.
func TestStructuredOutputIsNotSpliced(t *testing.T) {
	for _, c := range []struct {
		name, first, finish string // the first replica's answer
		drain               bool
		text                string // the client's
		calls               int32
	}{
		{"fails before output", "", "error", false, "{}", 2},
		{"fails after output", "{", "error", false, "{", 1},
		{"drains after output", "{", "", true, "{}", 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			var calls atomic.Int32
			var g *Gateway
			g = serve(t, Config{}, splice.Config{MaxSplices: 2, MaxRetries: 2, DrainGrace: 10 * time.Millisecond}, replica{
				rendered: `{"token_ids":[1],"sampling_params":{"max_tokens":9,"structured_outputs":{"json_object":true}}}`,
				generate: func(w http.ResponseWriter, r *http.Request) {
					if calls.Add(1) > 1 {
						sendChunk(w, []int{2, 3}, "{}", "stop")
						return
					}
					sendChunk(w, []int{2}, c.first, c.finish)
					if c.drain {
						u := "http://" + r.Host
						g.pool.Update([]balance.Endpoint{{Name: "a", URL: u, Terminating: true}, {Name: "b", URL: u, Ready: true}})
						time.Sleep(60 * time.Millisecond)
						sendChunk(w, []int{3}, "}", "stop")
					}
				},
			})
			got := ask(g)
			if got.Text != c.text || calls.Load() != c.calls || (got.Error == "") != (c.text == "{}") {
				t.Fatalf("text %q, %d calls, error %q", got.Text, calls.Load(), got.Error)
			}
		})
	}
}

func TestFirstTokenTimeoutCoversHeaders(t *testing.T) {
	start := time.Now()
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
	if time.Since(start) > 180*time.Millisecond {
		t.Fatal("first token timeout exceeded")
	}
	if got.Finish != "length" || len(got.Usage.Parity.Attempts) != 2 || got.Usage.Parity.Attempts[0].End != "stall" {
		t.Fatalf("finish %q error %q usage %+v", got.Finish, got.Error, got.Usage)
	}
}

func TestExtraHiddenCut(t *testing.T) {
	v := detsim.NewVocab()
	p := v.Encode("P")
	ids := []int{100, 198, detsim.TokIMStart, 172}
	step := detsim.NewDecodeStream(v, p, true, false).Step
	want := ""
	for _, id := range ids {
		want += step(id)
	}
	g := serve(t, Config{}, splice.Config{VerifySplice: true, MaxSplices: 1}, replica{
		rendered:   fmt.Sprintf(`{"token_ids":%v,"sampling_params":{"max_tokens":4,"skip_special_tokens":true,"stream_interval":3}}`, p),
		detokenize: func(i []int) string { return v.Decode(i, false) },
		generate: func(w http.ResponseWriter, r *http.Request) {
			var in struct {
				IDs []int `json:"token_ids"`
			}
			json.NewDecoder(r.Body).Decode(&in)
			step := detsim.NewDecodeStream(v, in.IDs, true, false).Step
			if firstAttempt(r) {
				sendChunk(w, ids[:3], step(ids[0])+step(ids[1])+step(ids[2]), "")
				return
			}
			sendChunk(w, ids[3:], step(ids[3]), "length")
		}})
	x := ask(g)
	if x.Text != want || x.Error != "" || x.Finish != "length" || !slices.Equal(x.IDs, ids) {
		t.Errorf("p=%v want %q got %q ids %v finish %q error %q", p, want, x.Text, x.IDs, x.Finish, x.Error)
	}
}

func TestExtraLiteral(t *testing.T) {
	for _, consistent := range []bool{false, true} {
		g := serve(t, Config{}, splice.Config{VerifySplice: true, MaxSplices: 1}, replica{rendered: upTo(3),
			detokenize: func(i []int) string {
				if len(i) == 1 {
					return "P"
				}
				if consistent && len(i) == 4 {
					return "Pa[1]b"
				}
				return "Pa[1]"
			},
			generate: func(w http.ResponseWriter, r *http.Request) {
				if firstAttempt(r) {
					sendChunk(w, []int{2, 3}, "a", "")
					return
				}
				sendChunk(w, []int{4}, "b", "length")
			}})
		x := ask(g)
		if !consistent {
			if x.Error == "" || x.Finish != "" || x.Text != "a[1]" {
				t.Fatalf("inconsistent final decode: %+v", x)
			}
			continue
		}
		if x.Text != "a[1]b" || x.Finish != "length" || x.Error != "" {
			t.Errorf("got %q ids %v finish %q", x.Text, x.IDs, x.Finish)
		}
	}
}

func TestExtraBadDecode(t *testing.T) {
	g := serve(t, Config{}, splice.Config{}, replica{rendered: upTo(3), generate: func(w http.ResponseWriter, r *http.Request) {
		if firstAttempt(r) {
			sendChunk(w, []int{2, 3}, "a", "")
			return
		}
		sendChunk(w, []int{4}, "Paé", "length")
	}})
	g.up = upstream.New(upstream.Options{Transport: badDecode{upstream.NewTransport(upstream.Options{})}})
	g.engine = splice.NewEngine(splice.Config{MaxSplices: 1, VerifySplice: true}, g.up, g.pool, nil, nil)
	defer g.engine.Wait()
	x := ask(g)
	if x.Finish != "" || x.Error == "" || x.Text != "a" {
		t.Errorf("got %q ids %v finish %q", x.Text, x.IDs, x.Finish)
	}
}

type badDecode struct{ http.RoundTripper }

func (d badDecode) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.URL.Path != "/detokenize" {
		return d.RoundTripper.RoundTrip(r)
	}
	r.Body.Close()
	return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader("{}"))}, nil
}

func TestExtraSlow(t *testing.T) {
	v := detsim.NewVocab()
	for n := range 8 {
		b := []byte("🦊🦊c é日")
		step := slowDetokenizer(v, v.Encode("ab"+string(b[:n])), true)
		s := ""
		for _, x := range b[n:] {
			s += step(3 + int(x))
		}
		want := string(b[n:])
		for !utf8.ValidString(want) {
			want = want[1:]
		}
		if s != want {
			t.Errorf("cut %d got %q want %q", n, s, want)
		}
	}
}

// A clean resume and a correct first delta do not validate the rest of
// the stream. Check before accepting the next ID, even on an empty finish.
func TestLaterResumedMismatch(t *testing.T) {
	for _, last := range []string{"wrong", ""} {
		got := ask(serve(t, Config{}, splice.Config{MaxSplices: 1, VerifySplice: true}, replica{
			rendered: upTo(3),
			generate: func(w http.ResponseWriter, r *http.Request) {
				if firstAttempt(r) {
					sendChunk(w, []int{2}, "a", "")
					return
				}
				sendChunk(w, []int{3}, "b", "")
				sendChunk(w, []int{4}, last, "length")
			},
			detokenize: func(ids []int) string { return "Pabc"[:len(ids)] },
		}))
		if got.Error == "" || got.Finish != "" || got.Text != "ab" || !slices.Equal(got.IDs, []int{2, 3}) || !got.Done || len(got.Malformed) > 0 {
			t.Errorf("last %q: %+v", last, got)
		}
	}
}

// restarting refuses each connection until the engines are back.
type restarting struct {
	http.RoundTripper
	back atomic.Int64
}

func (d *restarting) RoundTrip(r *http.Request) (*http.Response, error) {
	if time.Now().UnixNano() < d.back.Load() {
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}
	}
	return d.RoundTripper.RoundTrip(r)
}

func TestAllEnginesRestart(t *testing.T) {
	d := &restarting{RoundTripper: upstream.NewTransport(upstream.Options{})}
	g := serve(t, Config{}, splice.Config{}, replica{rendered: upTo(4), generate: func(w http.ResponseWriter, r *http.Request) {
		if firstAttempt(r) {
			sendChunk(w, []int{2, 3}, "ab", "")
			d.back.Store(time.Now().Add(300 * time.Millisecond).UnixNano())
			panic(http.ErrAbortHandler)
		}
		sendChunk(w, []int{4, 5}, "cd", "length")
	}})
	g.up = upstream.New(upstream.Options{Transport: d})
	g.engine = splice.NewEngine(splice.Config{MaxSplices: 2, MaxRetries: 2}, g.up, g.pool, nil, nil)
	defer g.engine.Wait()
	start := time.Now()
	if x := ask(g); x.Text != "abcd" {
		t.Errorf("after %v: text %q, error %q", time.Since(start).Round(time.Millisecond), x.Text, x.Error)
	}
}

func TestRestartPickWait(t *testing.T) {
	for _, before := range []bool{false, true} {
		d := &restarting{RoundTripper: upstream.NewTransport(upstream.Options{})}
		g := serve(t, Config{RequestTimeout: 3 * time.Second}, splice.Config{}, replica{rendered: upTo(4), generate: func(w http.ResponseWriter, r *http.Request) {
			if !before {
				sendChunk(w, []int{2, 3}, "ab", "")
			}
			d.back.Store(time.Now().Add(time.Minute).UnixNano())
			panic(http.ErrAbortHandler)
		}})
		g.up = upstream.New(upstream.Options{Transport: d})
		g.engine = splice.NewEngine(splice.Config{PickWait: 200 * time.Millisecond, MaxRetries: 2, MaxSplices: 2}, g.up, g.pool, nil, nil)
		start := time.Now()
		x := ask(g)
		elapsed := time.Since(start)
		g.engine.Wait()
		if x.Error == "" || x.Finish != "" || elapsed < 180*time.Millisecond || elapsed > time.Second || before && x.Text != "" || !before && x.Text != "ab" {
			t.Errorf("before=%v elapsed=%s result=%+v", before, elapsed, x)
		}
	}
}
