package checker

import (
	"strings"

	"github.com/JMBugarin/parity/internal/detsim"
)

// StopCut finds where stop strings end a text produced piece by piece. A
// stop string counts from the piece in which it completes; when several
// complete in the same piece the first to end wins, then the first in the list.
// It returns the index of that piece and the byte offset where the output ends,
// or -1.
func StopCut(pieces []string, stops []string, include bool) (piece, cut int, stop string) {
	var b strings.Builder
	for i, p := range pieces {
		prev := b.Len()
		b.WriteString(p)
		t := b.String()
		end, which := len(t)+1, ""
		for _, s := range stops {
			from := max(0, prev-len(s)+1)
			if k := strings.Index(t[from:], s); s != "" && k >= 0 && from+k+len(s) < end {
				end, which = from+k+len(s), s
			}
		}
		if which != "" {
			if !include {
				end -= len(which)
			}
			return i, end, which
		}
	}
	return -1, -1, ""
}

// DetsimExpected is what an uninterrupted detsim stream gives the client.
func DetsimExpected(m *detsim.Model, prompt []int, maxTokens int, sp detsim.Sampling, stops []string, include bool) *Expected {
	toks, stopped := m.Run(prompt, maxTokens, sp)
	ds := detsim.NewDecodeStream(m.Vocab, prompt, true, false)
	pieces := make([]string, len(toks))
	for i, t := range toks {
		pieces[i] = ds.Step(t)
	}
	e := &Expected{PromptTokens: len(prompt), Finish: "length"}
	if stopped {
		e.Finish = "stop"
	}
	if i, cut, stop := StopCut(pieces, stops, include); i >= 0 {
		e.IDs = toks[:i+1]
		e.Text = strings.Join(pieces[:i+1], "")[:cut]
		e.Finish, e.StopReason = "stop", stop
		return e
	}
	e.IDs = toks
	e.Text = strings.Join(pieces, "")
	return e
}

// DetsimDecode decodes client token IDs the way an uninterrupted engine
// would have, then applies the stop strings, giving the text those IDs must
// have produced.
func DetsimDecode(v *detsim.Vocab, prompt, ids []int, stops []string, include bool) string {
	ds := detsim.NewDecodeStream(v, prompt, true, false)
	pieces := make([]string, len(ids))
	for i, t := range ids {
		pieces[i] = ds.Step(t)
	}
	if i, cut, _ := StopCut(pieces, stops, include); i >= 0 {
		return strings.Join(pieces[:i+1], "")[:cut]
	}
	return strings.Join(pieces, "")
}

// DetsimSampled checks a sampled stream piecewise: each attempt must be a
// fresh sampled continuation of the prefix it was given, since the
// sampling RNG restarts at every splice.
func DetsimSampled(m *detsim.Model, prompt []int, t *Transcript, sp detsim.Sampling) *Violation {
	if t.Usage == nil || t.Usage.Parity == nil {
		return &Violation{"no_attempts", "usage.parity.attempts missing"}
	}
	ids := t.IDs
	next := 0
	for _, a := range t.Usage.Parity.Attempts {
		if a.StartAt != next {
			return &Violation{"attempt_bounds", "attempt " + itoa(a.N) + " starts at " + itoa(a.StartAt) + ", previous ended at " + itoa(next)}
		}
		if a.Tokens < 0 || a.Tokens > len(ids)-a.StartAt {
			return &Violation{"attempt_bounds", "attempt token range outside the stream"}
		}
		end := a.StartAt + a.Tokens
		next = end
		prefix := append(append([]int(nil), prompt...), ids[:a.StartAt]...)
		want, _ := m.Run(prefix, a.Tokens, sp)
		if v := CompareTokens(ids[a.StartAt:end], want); v != nil {
			v.Detail = "attempt " + itoa(a.N) + ": " + v.Detail
			return v
		}
	}
	if next != len(ids) {
		return &Violation{"attempt_bounds", "attempts cover " + itoa(next) + " of " + itoa(len(ids)) + " tokens"}
	}
	return nil
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	neg := n < 0
	if neg {
		n = -n
	}
	for n > 0 {
		b = append([]byte{byte('0' + n%10)}, b...)
		n /= 10
	}
	if neg {
		b = append([]byte{'-'}, b...)
	}
	return string(b)
}
