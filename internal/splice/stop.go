package splice

import "strings"

// StopMatcher enforces stop strings on a text stream. It holds back the
// longest suffix that could still grow into a stop string, so a stop string
// split across chunks, tokens or replicas is still found.
type StopMatcher struct {
	stops   []string
	include bool
	hold    string
	done    bool
}

func NewStopMatcher(stops []string, include bool) *StopMatcher {
	var s []string
	for _, st := range stops {
		if st != "" {
			s = append(s, st)
		}
	}
	return &StopMatcher{stops: s, include: include}
}

// Feed adds text and returns what may be sent now. When a stop string
// completes, matched is true, emit ends at the stop string (or after it with
// include_stop_str_in_output) and later calls return nothing.
func (m *StopMatcher) Feed(text string) (emit string, matched bool, stop string) {
	if m.done {
		return "", false, ""
	}
	if len(m.stops) == 0 {
		return text, false, ""
	}
	buf := m.hold + text
	cut, which := -1, ""
	for _, st := range m.stops {
		if i := strings.Index(buf, st); i >= 0 && (cut < 0 || i < cut) {
			cut, which = i, st
		}
	}
	if cut >= 0 {
		m.done = true
		m.hold = ""
		end := cut
		if m.include {
			end += len(which)
		}
		return buf[:end], true, which
	}
	k := m.heldSuffix(buf)
	m.hold = buf[len(buf)-k:]
	return buf[:len(buf)-k], false, ""
}

func (m *StopMatcher) heldSuffix(buf string) int {
	best := 0
	for _, st := range m.stops {
		for k := min(len(st)-1, len(buf)); k > best; k-- {
			if strings.HasPrefix(st, buf[len(buf)-k:]) {
				best = k
				break
			}
		}
	}
	return best
}

// Flush releases held text when the stream ends without a stop string.
func (m *StopMatcher) Flush() string {
	if m.done {
		return ""
	}
	h := m.hold
	m.hold = ""
	return h
}

// Held reports how many bytes are being held back.
func (m *StopMatcher) Held() int { return len(m.hold) }
