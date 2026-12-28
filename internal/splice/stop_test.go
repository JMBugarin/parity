package splice

import (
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
	if v := judge("abc", "abc"); v != (verdict{}) {
		t.Fatalf("equal: %+v", v)
	}
	if v := judge("abcdef", "abc"); v.missing != "def" || v.midChar {
		t.Fatalf("missing: %+v", v)
	}
	if v := judge("abc�", "abc"); v.missing != "" || !v.midChar {
		t.Fatalf("mid-char: %+v", v)
	}
	if v := judge("abcd�", "abc"); v.missing != "d" || !v.midChar {
		t.Fatalf("both: %+v", v)
	}
	if v := judge("xyz", "abc"); !v.conflict || v.midChar {
		t.Fatalf("conflict: %+v", v)
	}
	if v := judge("xyz\uFFFD", "abc"); !v.conflict || !v.midChar {
		t.Fatalf("conflict, mid-char: %+v", v)
	}
}
