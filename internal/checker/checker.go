// Package checker reads a client's view of a streamed chat completion and
// checks it for continuity: no lost, duplicated or reordered tokens, text
// equal to the decoded tokens, a proper ending and consistent usage.
package checker

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/JMBugarin/parity/internal/sse"
)

// Attempt mirrors the gateway's usage.parity.attempts entries.
type Attempt struct {
	N         int    `json:"attempt"`
	Replica   string `json:"replica"`
	StartAt   int    `json:"start_at"`
	Tokens    int    `json:"tokens"`
	End       string `json:"end"`
	Reprefill int    `json:"reprefill_tokens"`
}

type Usage struct {
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	TotalTokens      int     `json:"total_tokens"`
	Parity           *Parity `json:"parity"`
}

// Parity mirrors the gateway's usage.parity object.
type Parity struct {
	ReprefillTokens int       `json:"reprefill_tokens"`
	Failovers       int       `json:"failovers"`
	Attempts        []Attempt `json:"attempts"`
}

// Piece is one content chunk as the client received it.
type Piece struct {
	At   time.Duration
	Text string
	IDs  []int
}

// Transcript is everything the client saw.
type Transcript struct {
	IDsRequested bool
	Status       int
	Text         string
	IDs          []int
	Finish       string
	StopReason   any
	Usage        *Usage
	Notes        []string
	Pieces       []Piece
	Error        string
	Done         bool
	Malformed    []string
	RoleSent     bool
	FirstAt      time.Duration
	Elapsed      time.Duration
}

// MaxGap is the longest pause between consecutive content chunks, and the
// index of the chunk after it.
func (t *Transcript) MaxGap() (time.Duration, int) {
	var best time.Duration
	at := -1
	for i := 1; i < len(t.Pieces); i++ {
		if g := t.Pieces[i].At - t.Pieces[i-1].At; g > best {
			best, at = g, i
		}
	}
	return best, at
}

type streamChunk struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role    *string `json:"role"`
			Content *string `json:"content"`
		} `json:"delta"`
		FinishReason *string         `json:"finish_reason"`
		StopReason   json.RawMessage `json:"stop_reason"`
		TokenIDs     []int           `json:"token_ids"`
	} `json:"choices"`
	Usage *Usage          `json:"usage"`
	Error json.RawMessage `json:"error"`
}

// ReadIDs records a request for raw generation IDs even if none arrive.
func ReadIDs(resp *http.Response, start time.Time) *Transcript {
	t := Read(resp, start)
	t.IDsRequested = true
	return t
}

// Read consumes a streaming response.
func Read(resp *http.Response, start time.Time) *Transcript {
	t := &Transcript{Status: resp.StatusCode}
	defer func() { t.Elapsed = time.Since(start) }()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		t.Error = strings.TrimSpace(string(b))
		return t
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		b, _ := io.ReadAll(resp.Body)
		readJSON(t, b)
		return t
	}
	rd := sse.NewReader(resp.Body, 0)
	rd.ReturnComments = true
	var text strings.Builder
	for {
		ev, err := rd.Next()
		if err != nil {
			if err != io.EOF {
				t.Malformed = append(t.Malformed, "read: "+err.Error())
			}
			break
		}
		if ev.IsComment {
			t.Notes = append(t.Notes, string(ev.Data))
			continue
		}
		if bytes.Equal(ev.Data, []byte("[DONE]")) {
			if t.Done {
				t.Malformed = append(t.Malformed, "two [DONE] events")
			}
			t.Done = true
			continue
		}
		if t.Done {
			t.Malformed = append(t.Malformed, "data after [DONE]")
		}
		var c streamChunk
		if err := json.Unmarshal(ev.Data, &c); err != nil {
			t.Malformed = append(t.Malformed, "bad json: "+err.Error())
			continue
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			var e struct {
				Message string `json:"message"`
			}
			_ = json.Unmarshal(c.Error, &e)
			if e.Message == "" {
				e.Message = string(c.Error)
			}
			if t.Error != "" {
				t.Error += "\n"
			}
			t.Error += e.Message
			continue
		}
		if c.Usage != nil {
			t.Usage = c.Usage
		}
		for _, ch := range c.Choices {
			if ch.Delta.Role != nil {
				t.RoleSent = true
			}
			got := ""
			if ch.Delta.Content != nil {
				got = *ch.Delta.Content
			}
			if got != "" || len(ch.TokenIDs) > 0 {
				if t.Finish != "" {
					t.Malformed = append(t.Malformed, "output after the finish reason")
				}
				at := time.Since(start)
				if len(t.Pieces) == 0 {
					t.FirstAt = at
				}
				t.Pieces = append(t.Pieces, Piece{At: at, Text: got, IDs: ch.TokenIDs})
				text.WriteString(got)
				t.IDs = append(t.IDs, ch.TokenIDs...)
			}
			if ch.FinishReason != nil {
				if t.Finish != "" {
					t.Malformed = append(t.Malformed, "two finish reasons")
				}
				t.Finish = *ch.FinishReason
				if len(ch.StopReason) > 0 && string(ch.StopReason) != "null" {
					var v any
					_ = json.Unmarshal(ch.StopReason, &v)
					t.StopReason = v
				}
			}
		}
	}
	t.Text = text.String()
	return t
}

func readJSON(t *Transcript, b []byte) {
	var r struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
			StopReason   any    `json:"stop_reason"`
			TokenIDs     []int  `json:"token_ids"`
		} `json:"choices"`
		Usage *Usage `json:"usage"`
	}
	if err := json.Unmarshal(b, &r); err != nil || len(r.Choices) == 0 {
		t.Malformed = append(t.Malformed, "bad JSON response")
		return
	}
	t.Text = r.Choices[0].Message.Content
	t.IDs = r.Choices[0].TokenIDs
	t.Finish = r.Choices[0].FinishReason
	t.StopReason = r.Choices[0].StopReason
	t.Usage = r.Usage
	t.Done = true
}

// Violation is one broken property.
type Violation struct {
	Kind   string `json:"kind"`
	Detail string `json:"detail"`
}

func (v Violation) String() string { return v.Kind + ": " + v.Detail }

// Expected is the uninterrupted run's output.
type Expected struct {
	Text         string
	IDs          []int
	Finish       string
	StopReason   any
	PromptTokens int
}

// CompareTokens classifies the first difference between two token streams.
func CompareTokens(got, want []int) *Violation {
	n := min(len(got), len(want))
	i := 0
	for i < n && got[i] == want[i] {
		i++
	}
	if i == len(got) && i == len(want) {
		return nil
	}
	if i == n {
		if len(got) > len(want) {
			return &Violation{"extra_tokens", fmt.Sprintf("%d tokens past the expected %d", len(got)-len(want), len(want))}
		}
		return &Violation{"missing_tokens", fmt.Sprintf("stream ends at %d of %d tokens", len(got), len(want))}
	}
	switch {
	case hasPrefixAt(got, want, i, i+1):
		return &Violation{"lost", fmt.Sprintf("token %d (id %d) missing", i, want[i])}
	case hasPrefixAt(got, want, i+1, i) && i > 0 && got[i] == want[i-1]:
		return &Violation{"duplicated", fmt.Sprintf("token %d (id %d) repeated", i-1, got[i])}
	case hasPrefixAt(got, want, i+1, i):
		return &Violation{"inserted", fmt.Sprintf("unexpected token id %d at %d", got[i], i)}
	case i+1 < n && got[i] == want[i+1] && got[i+1] == want[i]:
		return &Violation{"reordered", fmt.Sprintf("tokens %d and %d swapped", i, i+1)}
	}
	return &Violation{"diverged", fmt.Sprintf("first difference at token %d: got %d want %d", i, got[i], want[i])}
}

// hasPrefixAt reports whether got[gi:] and want[wi:] agree on their
// common length and that length is at least one token.
func hasPrefixAt(got, want []int, gi, wi int) bool {
	if gi >= len(got) || wi >= len(want) {
		return false
	}
	a, b := got[gi:], want[wi:]
	m := min(len(a), len(b))
	for k := 0; k < m; k++ {
		if a[k] != b[k] {
			return false
		}
	}
	return true
}

func firstDiff(a, b string) int {
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// Check compares a transcript with the expected output. decoded is the
// client's token IDs decoded independently (text == detokenize(ids)); pass
// "" with skipDecode to skip that check.
func Check(t *Transcript, want *Expected, decoded string, skipDecode bool) []Violation {
	var out []Violation
	add := func(kind, f string, a ...any) { out = append(out, Violation{kind, fmt.Sprintf(f, a...)}) }
	if t.Status != http.StatusOK {
		add("http_error", "status %d: %s", t.Status, t.Error)
		return out
	}
	if t.Error != "" {
		add("stream_error", "%s", t.Error)
	}
	if !t.Done {
		add("no_done", "stream ended without [DONE]")
	}
	raw := t.IDsRequested || len(t.IDs) > 0 || want != nil || !skipDecode
	if t.Error == "" && (raw || !ChatFinish(t.Finish)) && t.Finish != "stop" && t.Finish != "length" && t.Finish != "repetition" {
		add("bad_finish", "finish reason %q", t.Finish)
	}
	for _, m := range t.Malformed {
		add("malformed", "%s", m)
	}
	if want != nil {
		if v := CompareTokens(t.IDs, want.IDs); v != nil {
			out = append(out, *v)
		}
		if t.Text != want.Text {
			i := firstDiff(t.Text, want.Text)
			add("text_mismatch", "byte %d: got %q want %q", i, clip(t.Text, i), clip(want.Text, i))
		}
		if t.Finish != want.Finish {
			add("finish_mismatch", "got %q want %q", t.Finish, want.Finish)
		}
		if t.StopReason != want.StopReason {
			add("stop_mismatch", "stop reason %v want %v", t.StopReason, want.StopReason)
		}
	}
	if !skipDecode && t.Text != decoded {
		i := firstDiff(t.Text, decoded)
		add("text_not_decoded_ids", "byte %d: text %q, decoded ids %q", i, clip(t.Text, i), clip(decoded, i))
	}
	if t.Usage != nil {
		if raw && t.Usage.CompletionTokens != len(t.IDs) {
			add("usage_mismatch", "completion_tokens %d but %d token ids sent", t.Usage.CompletionTokens, len(t.IDs))
		}
		if want != nil && want.PromptTokens > 0 && t.Usage.PromptTokens != want.PromptTokens {
			add("usage_mismatch", "prompt_tokens %d want %d", t.Usage.PromptTokens, want.PromptTokens)
		}
	}
	if u := t.Usage; u != nil && u.TotalTokens != u.PromptTokens+u.CompletionTokens {
		add("usage_mismatch", "total_tokens %d but %d + %d", u.TotalTokens, u.PromptTokens, u.CompletionTokens)
	}
	return out
}

func clip(s string, i int) string {
	lo := max(0, i-12)
	hi := min(len(s), i+24)
	return s[lo:hi]
}

// ChatFinish includes the chat-only endings returned by passthrough.
func ChatFinish(reason string) bool {
	switch reason {
	case "stop", "length", "repetition", "tool_calls", "function_call", "content_filter":
		return true
	}
	return false
}
