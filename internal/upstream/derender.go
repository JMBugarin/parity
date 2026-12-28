package upstream

import (
	"context"
	"encoding/json"
	"errors"
	"io"
)

type DerenderRequest struct {
	Model, RequestID string
	Prompt, IDs      []int
	State            json.RawMessage
	Rendered         *Rendered
}

type DerenderResult struct {
	Text   string
	State  json.RawMessage
	Inside bool
}

// Derender returns complete characters and preserves the opaque state for
// the next delta. Only the decode window is needed to detect a split rune.
func (c *Client) Derender(ctx context.Context, base string, r DerenderRequest) (DerenderResult, error) {
	params := map[string]any{"prompt": "-"}
	for _, k := range []string{"skip_special_tokens", "spaces_between_special_tokens"} {
		if r.Rendered != nil {
			if v, ok := r.Rendered.Bool(k); ok {
				params[k] = v
			}
		}
	}
	if r.IDs == nil {
		r.IDs = []int{}
	}
	body := map[string]any{"model": r.Model, "stream": true, "completion_request": params, "generate_chunk": map[string]any{"request_id": r.RequestID, "choices": []any{map[string]any{"index": 0, "token_ids": r.IDs}}}}
	if r.State != nil {
		body["stream_state"] = r.State
	} else if len(r.Prompt) > 0 {
		body["prompt_token_ids"] = r.Prompt[max(0, len(r.Prompt)-16):]
	}
	b, err := json.Marshal(body)
	if err != nil {
		return DerenderResult{}, err
	}
	resp, err := c.post(ctx, c.call, base+"/v1/completions/derender", b, nil)
	if err != nil {
		return DerenderResult{}, err
	}
	defer resp.Body.Close()
	b, err = io.ReadAll(io.LimitReader(resp.Body, (64<<20)+1))
	if err != nil {
		return DerenderResult{}, classify(err)
	}
	var out struct {
		Chunk struct {
			Choices []struct {
				Text  *string
				Index *int
			}
		}
		State json.RawMessage `json:"stream_state"`
		Error any
	}
	var st struct {
		IDs    []*int `json:"prev_token_ids"`
		Prefix *int   `json:"prefix_offset"`
		Read   *int   `json:"read_offset"`
	}
	invalid := &Error{Kind: KindDecode, Err: errors.New("invalid derender response")}
	if len(b) > 64<<20 || json.Unmarshal(b, &out) != nil || out.Error != nil || len(out.Chunk.Choices) != 1 || json.Unmarshal(out.State, &st) != nil || st.IDs == nil || st.Prefix == nil || st.Read == nil || *st.Prefix < 0 || *st.Prefix > *st.Read || *st.Read > len(st.IDs) {
		return DerenderResult{}, invalid
	}
	for _, id := range st.IDs {
		if id == nil || *id < 0 {
			return DerenderResult{}, invalid
		}
	}
	ch := out.Chunk.Choices[0]
	if ch.Index == nil || *ch.Index != 0 || ch.Text == nil {
		return DerenderResult{}, invalid
	}
	return DerenderResult{*ch.Text, out.State, len(st.IDs) > *st.Read}, nil
}
