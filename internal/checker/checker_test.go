package checker

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/detsim"
)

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
		w := httptest.NewRecorder()
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range c.events {
			_, _ = w.WriteString("data: " + ev + "\n\n")
		}
		got := Read(w.Result(), time.Now())
		var kinds []string
		for _, v := range Check(got, nil, "", true) {
			if v.Kind != "usage_mismatch" {
				kinds = append(kinds, v.Kind)
			}
		}
		if strings.Join(kinds, ",") != c.kinds {
			t.Errorf("%s: got %v, want %q", c.name, kinds, c.kinds)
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

func TestRequestedIDsMissing(t *testing.T) {
	w := httptest.NewRecorder()
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteString("data: " + `{"choices":[{"finish_reason":"tool_calls"}],"usage":{"completion_tokens":1}}` + "\n\ndata: [DONE]\n\n")
	got := Check(ReadIDs(w.Result(), time.Now()), nil, "", true)
	if len(got) != 2 || got[0].Kind != "bad_finish" || got[1].Kind != "usage_mismatch" {
		t.Fatal(got)
	}
}
