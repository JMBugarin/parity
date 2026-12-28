package upstream

import (
	"bufio"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/detsim"
)

type recordedWindow struct {
	IDs    []int `json:"prev_token_ids"`
	Prefix int   `json:"prefix_offset"`
	Read   int   `json:"read_offset"`
}

func TestRecordedDerender(t *testing.T) {
	f, err := os.Open("../../docs/evidence/M0/derender.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sim := detsim.New(detsim.Config{ModelName: "qwen3-0.6b"})
	// Only the vocabulary entries exercised by the recordings are needed.
	sim.Vocab.Tokens = make([]detsim.Token, 151646)
	for id, piece := range map[int]string{64: "a", 65: "b", 87: "x", 9284: "\xf0\x9f", 103: "\xaa", 238: "\x90", 11162: " \xf0\x9f", 104: "\xab", 254: "\xa0", 151644: "<|im_start|>", 151645: "<|im_end|>", 27: "<", 91: "|", 318: "im", 4906: "_start", 29: ">", 198: "\n"} {
		sim.Vocab.Tokens[id] = detsim.Token{Bytes: []byte(piece), Special: id >= 151644}
	}
	srv := httptest.NewServer(sim)
	defer srv.Close()
	rd := bufio.NewScanner(f)
	count := 0
	for rd.Scan() {
		var x struct {
			Case, Path string
			Status     int
			Request    struct {
				Model  string
				Prompt []int                      `json:"prompt_token_ids"`
				State  json.RawMessage            `json:"stream_state"`
				Params map[string]json.RawMessage `json:"completion_request"`
				Chunk  struct {
					ID      string `json:"request_id"`
					Choices []struct {
						IDs []int `json:"token_ids"`
					}
				} `json:"generate_chunk"`
			}
			Response json.RawMessage
		}
		if err := json.Unmarshal(rd.Bytes(), &x); err != nil {
			t.Fatal(err)
		}
		count++
		t.Run(x.Case, func(t *testing.T) {
			replay := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != x.Path || r.Method != "POST" {
					t.Error(r.URL)
				}
				w.WriteHeader(x.Status)
				w.Write(x.Response)
			}))
			defer replay.Close()
			var want struct {
				Chunk struct{ Choices []struct{ Text string } }
				State recordedWindow `json:"stream_state"`
			}
			if err := json.Unmarshal(x.Response, &want); err != nil {
				t.Fatal(err)
			}
			req := DerenderRequest{Model: x.Request.Model, RequestID: x.Request.Chunk.ID, IDs: x.Request.Chunk.Choices[0].IDs, State: x.Request.State, Prompt: x.Request.Prompt, Rendered: &Rendered{Sampling: x.Request.Params}}
			for _, base := range []string{replay.URL, srv.URL} {
				got, err := New(Options{}).Derender(t.Context(), base, req)
				if x.Status != 200 {
					var ue *Error
					if !errors.As(err, &ue) || ue.Status != x.Status {
						t.Errorf("expected %d, got %v", x.Status, err)
					}
					continue
				}
				var state recordedWindow
				if err != nil || json.Unmarshal(got.State, &state) != nil || !reflect.DeepEqual(state, want.State) || got.Text != want.Chunk.Choices[0].Text || got.Inside != (len(state.IDs) > state.Read) {
					t.Errorf("%s got %q %+v %v want %+v", base, got.Text, state, err, want)
				}
			}
		})
	}
	if rd.Err() != nil || count != 12 {
		t.Fatal(count, rd.Err())
	}
}

func TestDerenderContract(t *testing.T) {
	const valid = `{"chunk":{"choices":[{"index":0,"text":""}]},"stream_state":{"prev_token_ids":[1],"prefix_offset":0,"read_offset":0,"extra":42}}`
	for _, bad := range []string{"{}", "null", strings.Replace(valid, `"text":""`, `"text":null`, 1), strings.Replace(valid, "[1]", "[null]", 1), strings.Replace(valid, `"prefix_offset":0`, `"prefix_offset":"0"`, 1), strings.Replace(valid, "read_offset", "missing", 1), strings.Replace(valid, `"read_offset":0`, `"read_offset":2`, 1)} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(bad)) }))
		_, err := New(Options{}).Derender(t.Context(), srv.URL, DerenderRequest{})
		srv.Close()
		if err == nil {
			t.Error("accepted", bad)
		}
	}
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		params := body["completion_request"].(map[string]any)
		if body["stream"] != true || params["prompt"] != "-" || params["skip_special_tokens"] != false || params["spaces_between_special_tokens"] != false {
			t.Error(body)
		}
		state, ok := body["stream_state"]
		if ok != (calls.Add(1) == 2) {
			t.Error("expected state only on the second request", body)
		}
		if ok {
			if body["prompt_token_ids"] != nil || state.(map[string]any)["extra"] != float64(42) {
				t.Error(body)
			}
		} else if tail, ok := body["prompt_token_ids"].([]any); !ok || len(tail) != 16 || tail[0] != float64(4) || tail[15] != float64(19) {
			t.Error(body)
		}
		w.Write([]byte(valid))
	}))
	defer srv.Close()
	req := DerenderRequest{Prompt: make([]int, 20), Rendered: &Rendered{Sampling: map[string]json.RawMessage{"skip_special_tokens": []byte("false"), "spaces_between_special_tokens": []byte("false")}}}
	for i := range req.Prompt {
		req.Prompt[i] = i
	}
	for range 2 {
		got, err := New(Options{}).Derender(t.Context(), srv.URL, req)
		if err != nil {
			t.Fatal(err)
		}
		req.State = got.State
	}
}

func TestDerenderTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(new(any))
		select {
		case <-r.Context().Done():
		case <-time.After(time.Second):
		}
	}))
	defer srv.Close()
	start := time.Now()
	_, err := New(Options{CallTimeout: 30 * time.Millisecond}).Derender(t.Context(), srv.URL, DerenderRequest{})
	if err == nil || time.Since(start) > 500*time.Millisecond {
		t.Fatal(err)
	}
}
