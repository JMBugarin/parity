//go:build parity_e1

package gateway_test

import (
	"fmt"
	"maps"
	"math/rand"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/JMBugarin/parity/internal/balance"
	"github.com/JMBugarin/parity/internal/detsim"
	"github.com/JMBugarin/parity/internal/harness"
)

// schedule is one stream of the E1 sweep. docs/e1.md has the protocol.
type schedule struct {
	kind   string
	call   call
	refuse bool     // Refuse one /detokenize call.
	ends   []string // How each attempt must end.
}

var kinds = []string{"die", "cut", "eof", "err", "abort", "5xx", "die twice", "holdback", "chunk", "drip"}

func schedules(v *detsim.Vocab, m *detsim.Model, n int) []schedule {
	r := rand.New(rand.NewSource(27))
	out := make([]schedule, n)
	for i := range out {
		length := 32 + r.Intn(65)
		at := 1 + r.Intn(length-1)
		s := schedule{kind: kinds[i%10], ends: []string{"reset", "length"}}
		if i%100 == 99 {
			s.kind = "stall"
		}
		fault := fmt.Sprintf("1:die@%d", at)
		switch s.kind {
		case "cut":
			fault = fmt.Sprintf("1:cut@%d", at)
		case "eof":
			fault, s.ends[0] = fmt.Sprintf("1:eof@%d", at), "eof"
		case "err":
			fault, s.ends[0] = fmt.Sprintf("1:err@%d", at), "error_event"
		case "abort":
			fault, s.ends[0] = fmt.Sprintf("1:abort@%d", at), "engine_abort"
		case "5xx":
			fault, s.ends[0] = "1:5xx", "5xx"
		case "die twice":
			at = 1 + r.Intn(length-2)
			fault = fmt.Sprintf("1:die@%d;2:die@%d", at, r.Intn(length-at))
			s.ends = []string{"reset", "reset", "length"}
		case "holdback":
			fault = fmt.Sprintf("1:holdback,die@%d", at)
		case "chunk":
			fault = "*:chunk=3;" + fault
		case "drip":
			fault = "*:drip/1ms;" + fault
		case "stall":
			fault, s.ends[0] = fmt.Sprintf("1:stall@%d/1s", at), "stall"
		}
		s.call = call{content: fmt.Sprintf("fox 🦊 日本 %d", i), maxTokens: length, stream: true, ignoreEOS: true, fault: fault}

		// The text on both sides of the first fault.
		prompt := v.ChatPrompt([]detsim.Message{{Role: "user", Content: s.call.content}})
		ids, _ := m.Run(prompt, length, detsim.Sampling{IgnoreEOS: true})
		ds := detsim.NewDecodeStream(v, prompt, true, false)
		var before, after string
		for j, id := range ids {
			if j < at {
				before += ds.Step(id)
			} else {
				after += ds.Step(id)
			}
		}
		switch s.kind {
		case "die", "cut", "eof", "err", "abort", "5xx", "drip", "stall":
			// One token per event, so the reference shows where a stop string ends.
			if left, right := []rune(before), []rune(after); i%7 == 3 && len(left) > 1 && len(right) > 1 {
				stop := string(left[len(left)-2:]) + string(right[:2])
				if strings.Index(before+after, stop) == len(before)-len(string(left[len(left)-2:])) {
					s.call.stop, s.ends[len(s.ends)-1] = []string{stop}, "stop_string"
				}
			}
		}
		switch s.kind {
		case "eof", "err", "abort":
			// Every token arrives, so there is a resume point to check.
			if i%11 == 5 && before != "" {
				s.refuse, s.ends = true, slices.Insert(s.ends, 1, "verify")
			}
		}
		out[i] = s
	}
	return out
}

func TestSchedules(t *testing.T) {
	n := 10000
	if v := os.Getenv("PARITY_STREAMS"); v != "" {
		var err error
		if n, err = strconv.Atoi(v); err != nil {
			t.Fatal(err)
		}
	}
	const shards = 8
	var (
		mu         sync.Mutex
		done       = map[string]int{}
		violations = map[string]int{}
		counted    = map[string]int{} // By the gateway itself.
		bad        int
	)
	model := detsim.New(detsim.Config{Seed: 11, EOSPeriod: 300})
	all := schedules(model.Vocab, model.Model, n)
	t.Run("streams", func(t *testing.T) {
		for shard := range shards {
			t.Run(strconv.Itoa(shard), func(t *testing.T) {
				t.Parallel()
				var refuse atomic.Int64
				// Only a stream that must stall may do so, also on a busy computer.
				calm := cluster(t, func(o *harness.Options) {
					o.Detsim.RefuseDetokenize = &refuse
					o.Stall = balance.StallConfig{Min: 2 * time.Second}
				})
				stalls := cluster(t, func(o *harness.Options) {
					o.Stall = balance.StallConfig{Min: 250 * time.Millisecond, Max: 250 * time.Millisecond}
				})
				for i := shard; i < n; i += shards {
					s, c := all[i], calm
					if s.kind == "stall" {
						c = stalls
					}
					refuse.Store(0)
					if s.refuse {
						refuse.Store(1)
					}
					got, vs := compare(t, c, s.call)
					var ends []string
					if got.Usage != nil && got.Usage.Parity != nil {
						for _, a := range got.Usage.Parity.Attempts {
							ends = append(ends, a.End)
						}
					}
					mu.Lock()
					done[s.kind]++
					if len(vs) > 0 {
						bad++
					}
					for _, v := range vs {
						violations[v.Kind]++
					}
					mu.Unlock()
					if mutated {
						continue
					}
					if len(vs) > 0 {
						t.Fatalf("schedule %d, fault %q, stop %q: %v\nnotes %v\nusage %+v", i, s.call.fault, s.call.stop, vs, got.Notes, got.Usage)
					}
					if !slices.Equal(ends, s.ends) {
						t.Fatalf("schedule %d, fault %q: attempts ended with %q, want %q", i, s.call.fault, ends, s.ends)
					}
				}
				mu.Lock()
				defer mu.Unlock()
				for _, c := range []*harness.Cluster{calm, stalls} {
					for _, line := range metrics(c, "parity_continuity_violations_total{") {
						var kind string
						var n int
						if _, err := fmt.Sscanf(line, "parity_continuity_violations_total{kind=%q} %d", &kind, &n); err != nil {
							t.Errorf("%s: %v", line, err)
						}
						counted[kind] += n
					}
				}
			})
		}
	})
	attempts, stops, refused := map[int]int{}, 0, 0
	for _, s := range all {
		attempts[len(s.ends)]++
		if s.call.stop != nil {
			stops++
		}
		if s.refuse {
			refused++
		}
	}
	for _, kind := range slices.Sorted(maps.Keys(done)) {
		t.Logf("%-9s %5d streams", kind, done[kind])
	}
	t.Logf("%d streams, %d with two attempts, %d with three, %d with a stop string across the first fault, %d with a refused check",
		n, attempts[2], attempts[3], stops, refused)
	t.Logf("%d of %d streams break a rule: %v", bad, n, violations)
	t.Logf("the gateway counted %v", counted)
	if bad > 0 || !maps.Equal(counted, map[string]int{"text_conflict": 0, "usage_mismatch": 0}) {
		t.Fail()
	}
}
