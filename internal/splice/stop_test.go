package splice

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func feedAll(m *StopMatcher, parts ...string) (out string, matched bool, stop string) {
	var b strings.Builder
	for _, p := range parts {
		e, ok, s := m.Feed(p)
		b.WriteString(e)
		if ok {
			return b.String(), true, s
		}
	}
	b.WriteString(m.Flush())
	return b.String(), false, ""
}

func TestStopMatcher(t *testing.T) {
	cases := []struct {
		name    string
		stops   []string
		include bool
		parts   []string
		out     string
		matched bool
	}{
		{"none", nil, false, []string{"abc", "def"}, "abcdef", false},
		{"split", []string{"STOP"}, false, []string{"go ST", "OP now"}, "go ", true},
		{"three ways", []string{"STOP"}, false, []string{"x S", "T", "OP"}, "x ", true},
		{"include", []string{"STOP"}, true, []string{"go ST", "OP now"}, "go STOP", true},
		{"at start", []string{"ab"}, false, []string{"a", "b", "c"}, "", true},
		{"false prefix released", []string{"STOP"}, false, []string{"ST", "AY"}, "STAY", false},
		{"first to end wins", []string{"abcd", "bc"}, false, []string{"xabcd"}, "xa", true},
		{"then the first in the list", []string{"bc", "abc"}, false, []string{"xabc"}, "xa", true},
		{"multibyte", []string{"日本"}, false, []string{"い日", "本語"}, "い", true},
		{"held at end flushed", []string{"END"}, false, []string{"the E", "N"}, "the EN", false},
		{"overlapping prefixes", []string{"aab"}, false, []string{"a", "a", "a", "b"}, "a", true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := NewStopMatcher(c.stops, c.include)
			out, matched, _ := feedAll(m, c.parts...)
			if out != c.out || matched != c.matched {
				t.Fatalf("got %q %v, want %q %v", out, matched, c.out, c.matched)
			}
		})
	}
}

func TestStopMatcherNeverReleasesAStopPrefix(t *testing.T) {
	m := NewStopMatcher([]string{"<|end|>"}, false)
	out, _, _ := m.Feed("hello <|e")
	if out != "hello " || m.Held() != 3 {
		t.Fatalf("released %q, held %d", out, m.Held())
	}
	out, matched, stop := m.Feed("nd|> more")
	if !matched || out != "" || stop != "<|end|>" {
		t.Fatalf("got %q %v %q", out, matched, stop)
	}
	if e, _, _ := m.Feed("x"); e != "" {
		t.Fatal("text after a match must be dropped")
	}
}

// vLLM v0.34.0 looks at the whole text after every token, once there are more
// than min_tokens. The matcher must give the same answer for any chunks.
func TestStopMatcherAgreesWithVLLM(t *testing.T) {
	rnd := rand.New(rand.NewPCG(3, 5))
	word := func(n int) string {
		b := make([]byte, n)
		for i := range b {
			b[i] = "ab"[rnd.IntN(2)]
		}
		return string(b)
	}
	for range 20000 {
		stops, tokens := make([]string, 1+rnd.IntN(3)), make([]string, 1+rnd.IntN(10))
		for i := range stops {
			stops[i] = word(1 + rnd.IntN(4))
		}
		for i := range tokens {
			tokens[i] = word(rnd.IntN(4))
		}
		minTokens, include := rnd.IntN(4), rnd.IntN(2) == 0

		want, wantStop := "", ""
		for i, tok := range tokens {
			want += tok
			end := len(want) + 1
			for _, st := range stops {
				from := max(0, len(want)-len(tok)-len(st)+1)
				if k := strings.Index(want[from:], st); i >= minTokens && k >= 0 && from+k+len(st) < end {
					end, wantStop = from+k+len(st), st
				}
			}
			if wantStop != "" {
				if !include {
					end -= len(wantStop)
				}
				want = want[:end]
				break
			}
		}

		m := NewStopMatcher(stops, include)
		got, stop := "", ""
		for i := 0; i < len(tokens) && stop == ""; {
			if i < minTokens {
				got += m.Skip(tokens[i])
				i++
				continue
			}
			n := min(1+rnd.IntN(3), len(tokens)-i)
			out, _, st := m.Feed(strings.Join(tokens[i:i+n], ""))
			got, stop, i = got+out, st, i+n
		}
		if got += m.Flush(); got != want || stop != wantStop {
			t.Fatalf("tokens %q, stops %q, min_tokens %d: got %q %q, want %q %q", tokens, stops, minTokens, got, stop, want, wantStop)
		}
	}
}

func TestJudge(t *testing.T) {
	for _, c := range []struct {
		decoded, sent string
		want          verdict
	}{
		{"abc", "abc", verdict{}},
		{"abcdef", "abc", verdict{missing: "def"}},
		{"abc<|im_end|>", "abc", verdict{missing: "<|im_end|>"}},
		{"abcd</s>[TOOL_CALLS]", "abc", verdict{missing: "d</s>[TOOL_CALLS]"}},
		{"abc <b c>", "abc", verdict{missing: " <b c>"}},
		{"a<|x|>bc", "abc", verdict{conflict: true}},
		{"a<|x|>bcd", "abc", verdict{conflict: true}},
		{"a<b>cd", "a<b>c", verdict{missing: "d"}},
		{"abc\uFFFD", "abc", verdict{cut: 1}},
		{"abcd\uFFFD\uFFFD", "abc", verdict{cut: 3}},
		{"abc\uFFFD", "abc\uFFFD", verdict{cut: 1}},
		{"a<|x|>bc\uFFFD", "abc", verdict{cut: 1, conflict: true}},
		{"abc<|x|> \uFFFD", "abc", verdict{cut: 7}},
		{"xyz", "abc", verdict{conflict: true}},
		{"xyz\uFFFD", "abc", verdict{cut: 1, conflict: true}},
	} {
		if got := judge(c.decoded, c.sent); got != c.want {
			t.Errorf("judge(%q, %q) = %+v, want %+v", c.decoded, c.sent, got, c.want)
		}
	}
}

func TestReadings(t *testing.T) {
	for _, c := range []struct {
		raw, want string
		chars     int
		out       []string
	}{
		{"🦊b", "🦊b", 1, []string{"🦊b"}},
		{"🦊", "🦊b", 1, []string{"🦊"}},
		{"user a🦊b", "🦊b", 1, []string{"🦊b"}},
		{"user a🦊", "🦊b", 1, []string{"🦊"}},
		{"user x🦊b", "🦊b", 1, nil},
		{"user a", "🦊b", 1, nil},
		{"b", "🦊b", 1, []string{"🦊b"}},
		{" b", " 🦊 b", 2, []string{" 🦊 b"}},
		{"c", "🦊bc", 1, nil},
		{"x", "🦊b", 1, nil},
		{"", "🦊b", 1, []string{"", "🦊"}},
		{"🦊", "🦊🦊", 1, []string{"🦊", "🦊🦊"}},
	} {
		got := (&cut{chars: c.chars, sent: "a", raw: c.raw}).readings(c.want)
		if !slices.Equal(got, c.out) {
			t.Errorf("%q as part of %q: got %q, want %q", c.raw, c.want, got, c.out)
		}
	}
	if got := (&cut{chars: 1, sent: "🦊", raw: "🦊🦊🦊"}).readings("🦊🦊"); !slices.Equal(got, []string{"🦊", "🦊🦊"}) {
		t.Errorf("repeated after the whole prompt: got %q", got)
	}
}
