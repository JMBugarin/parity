package checker

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/detsim"
)

func read(events ...string) *Transcript {
	w := httptest.NewRecorder()
	w.Header().Set("Content-Type", "text/event-stream")
	for _, ev := range events {
		_, _ = w.WriteString("data: " + ev + "\n\n")
	}
	return Read(w.Result(), time.Now())
}

func TestStreamEndings(t *testing.T) {
	const (
		text  = `{"choices":[{"delta":{"content":"a"},"token_ids":[2]}]}`
		stop  = `{"choices":[{"delta":{},"finish_reason":"stop"}]}`
		abort = `{"choices":[{"delta":{},"finish_reason":"abort"}]}`
		usage = `{"choices":[],"usage":{"completion_tokens":1}}`
		done  = "[DONE]"
	)
	for _, c := range []struct {
		name   string
		events []string
		kinds  string
	}{
		{"complete", []string{text, stop, usage, done}, ""},
		{"no finish", []string{text, done}, "bad_finish"},
		{"no events", []string{done}, "bad_finish"},
		{"aborted", []string{text, abort, done}, "bad_finish"},
		{"no done", []string{text, stop}, "no_done"},
		{"output after the finish", []string{text, stop, text, done}, "malformed"},
		{"two done", []string{text, stop, done, done}, "malformed"},
		{"data after done", []string{text, stop, done, usage}, "malformed"},
	} {
		var kinds []string
		for _, v := range Check(read(c.events...), nil, "", true) {
			if v.Kind != "usage_mismatch" {
				kinds = append(kinds, v.Kind)
			}
		}
		if strings.Join(kinds, ",") != c.kinds {
			t.Errorf("%s: got %v, want %q", c.name, kinds, c.kinds)
		}
	}
}

// TestUsageAndStopReason changes one field of a correct answer at a time.
func TestUsageAndStopReason(t *testing.T) {
	const (
		text   = `{"choices":[{"delta":{"content":"a"},"token_ids":[2]}]}`
		stop   = `{"choices":[{"delta":{},"finish_reason":"stop","stop_reason":"b"}]}`
		length = `{"choices":[{"delta":{},"finish_reason":"length"}]}`
		usage  = `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`
	)
	byStop := &Expected{Text: "a", IDs: []int{2}, Finish: "stop", StopReason: "b", PromptTokens: 3}
	atLimit := &Expected{Text: "a", IDs: []int{2}, Finish: "length", PromptTokens: 3}
	for _, c := range []struct {
		name, finish, usage string
		want                *Expected
		kind                string
	}{
		{"stop string", stop, usage, byStop, ""},
		{"token limit", length, usage, atLimit, ""},
		{"total of zero", stop, strings.Replace(usage, ":4", ":0", 1), byStop, "usage_mismatch"},
		{"another stop string", strings.Replace(stop, `"b"`, `"c"`, 1), usage, byStop, "stop_mismatch"},
		{"no stop string", strings.Replace(stop, `"b"`, "null", 1), usage, byStop, "stop_mismatch"},
		{"stop string at the limit", strings.Replace(stop, `"stop"`, `"length"`, 1), usage, atLimit, "stop_mismatch"},
	} {
		vs := Check(read(text, c.finish, c.usage, "[DONE]"), c.want, "a", false)
		if c.kind == "" && len(vs) > 0 || c.kind != "" && (len(vs) != 1 || vs[0].Kind != c.kind) {
			t.Errorf("%s: got %v, want %q", c.name, vs, c.kind)
		}
	}
}

func TestAttemptBounds(t *testing.T) {
	m := &detsim.Model{Vocab: detsim.NewVocab(), Seed: 1}
	for _, tokens := range []int{-1, 2, int(^uint(0) >> 1)} {
		got := &Transcript{Status: http.StatusOK, IDs: []int{5}, Usage: &Usage{}}
		got.Usage.Parity = &Parity{Attempts: []Attempt{{N: 1, Tokens: tokens}}}
		if v := DetsimSampled(m, []int{1}, got, detsim.Sampling{}); v == nil || v.Kind != "attempt_bounds" {
			t.Errorf("%d tokens: got %v", tokens, v)
		}
	}
}

func TestCompareTokens(t *testing.T) {
	want := []int{1, 2, 3, 4, 5}
	cases := map[string][]int{
		"":               {1, 2, 3, 4, 5},
		"lost":           {1, 2, 4, 5},
		"duplicated":     {1, 2, 3, 3, 4, 5},
		"reordered":      {1, 3, 2, 4, 5},
		"diverged":       {1, 2, 9, 9, 9},
		"extra_tokens":   {1, 2, 3, 4, 5, 6},
		"missing_tokens": {1, 2, 3},
		"inserted":       {1, 2, 7, 3, 4, 5},
	}
	for kind, got := range cases {
		v := CompareTokens(got, want)
		switch {
		case kind == "" && v != nil:
			t.Errorf("identical streams: %v", v)
		case kind != "" && (v == nil || v.Kind != kind):
			t.Errorf("%v: got %v", got, v)
		}
	}
}

func TestStopCut(t *testing.T) {
	pieces := []string{"go ", "ST", "OP", " now"}
	if i, cut, s := StopCut(pieces, []string{"STOP"}, false); i != 2 || cut != 3 || s != "STOP" {
		t.Fatalf("got %d %d %q", i, cut, s)
	}
	if i, cut, _ := StopCut(pieces, []string{"STOP"}, true); i != 2 || cut != 7 {
		t.Fatalf("include: %d %d", i, cut)
	}
	if _, cut, s := StopCut([]string{"xabcd"}, []string{"abcd", "bc", "abc"}, false); cut != 2 || s != "bc" {
		t.Fatalf("overlapping: %d %q", cut, s)
	}
	if i, _, _ := StopCut(pieces, []string{"nope"}, false); i != -1 {
		t.Fatal("false match")
	}
}

// TestRollingAnswer calculates the answer that the client of E4 expects.
func TestRollingAnswer(t *testing.T) {
	m := detsim.New(detsim.Config{Seed: 1})
	prompt := m.Vocab.ChatPrompt([]detsim.Message{{Role: "user", Content: "Parity E4"}})
	e := DetsimExpected(m.Model, prompt, 128, detsim.Sampling{IgnoreEOS: true}, nil, false)
	ids := strings.Join(strings.Fields(fmt.Sprint(e.IDs)), ", ")
	answer := fmt.Sprintf("%x", sha256.Sum256([]byte(fmt.Sprintf("%d %s %s", e.PromptTokens, ids, e.Text))))
	client, err := os.ReadFile("../../deploy/rolling/client.py")
	if err != nil {
		t.Fatal(err)
	}
	if len(e.IDs) != 128 || !strings.Contains(string(client), `ANSWER = "`+answer+`"`) {
		t.Errorf("client.py does not have the answer with %d prompt and %d answer tokens: %s", e.PromptTokens, len(e.IDs), answer)
	}
}

func TestRequestedIDsMissing(t *testing.T) {
	w := httptest.NewRecorder()
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteString("data: " + `{"choices":[{"finish_reason":"tool_calls"}],"usage":{"completion_tokens":1,"total_tokens":1}}` + "\n\ndata: [DONE]\n\n")
	got := Check(ReadIDs(w.Result(), time.Now()), nil, "", true)
	if len(got) != 2 || got[0].Kind != "bad_finish" || got[1].Kind != "usage_mismatch" {
		t.Fatal(got)
	}
}
