package splice

import (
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
		{"earliest wins", []string{"cd", "abc"}, false, []string{"xxabcd"}, "xx", true},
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

func TestJudge(t *testing.T) {
	for _, c := range []struct {
		decoded, sent string
		want          verdict
	}{
		{"abc", "abc", verdict{}},
		{"abcdef", "abc", verdict{missing: "def"}},
		{"abc<|im_end|>", "abc", verdict{}},
		{"abcd</s>[TOOL_CALLS]", "abc", verdict{missing: "d"}},
		{"abc <b c>", "abc", verdict{missing: " <b c>"}},
		{"a<|x|>bc", "abc", verdict{}},
		{"a<|x|>bcd", "abc", verdict{missing: "d"}},
		{"a<b>cd", "a<b>c", verdict{missing: "d"}},
		{"abc\uFFFD", "abc", verdict{cut: 1}},
		{"abcd\uFFFD\uFFFD", "abc", verdict{cut: 3}},
		{"abc\uFFFD", "abc\uFFFD", verdict{cut: 1}},
		{"a<|x|>bc\uFFFD", "abc", verdict{cut: 1}},
		{"abc<|x|> \uFFFD", "abc", verdict{cut: 1, conflict: true}},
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
