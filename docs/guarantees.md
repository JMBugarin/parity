# Guarantees (v0)

What Parity promises a client, under which conditions, and what it does not promise. v0 is the target from the spec; each row gains an evidence link as its experiment lands.

| Property | Promise | Conditions | Evidence |
|---|---|---|---|
| Continuity | One SSE stream per request, with no lost, duplicated or reordered tokens. After a verified resume, the text agrees with the visible decode under the rules below. | `n = 1`, at most 2 failovers (`--max-splices`), within the request deadline | E1 |
| Identity | The resumed stream is byte-identical to the uninterrupted one. | Greedy decoding, no frequency or presence penalties, the same image, flags and attention backend on every replica, batch invariance on. Measured, not assumed. | [M1](evidence/M1/VERIFICATION.md) on a CPU, one request at a time. E3 for GPUs. |
| Sampled decoding | Continuity only. The continuation is a valid sample, not the same one, because a seeded RNG restarts at the splice. | `temperature > 0` | E1 |
| Stop strings | Enforced at the gateway, so a stop string that straddles a splice still stops the stream. | Always. Engines get `stop_token_ids` only. | E1 |
| Endings | A `finish_reason` is sent only when an engine or a stop string ended the answer. Any other end is an HTTP error, or an error event if output has started. | Always | E1 |
| Usage | `prompt_tokens` is the original prompt and `completion_tokens` counts every token sent. Re-prefilled tokens are reported separately (`usage.parity.reprefill_tokens`). | Always | E1 |
| Cancellation | A client disconnect aborts the upstream request. A replica abandoned after a stall is aborted before the stream resumes elsewhere. | Best effort if that replica is unreachable | E1 |

## Text after a resume

These checks require `--verify-splice=true`, matching tokenizers and a working `/detokenize`. They assume vLLM releases complete characters, flushes delayed text on a normal finish and uses single-token special names of the form `<...>` or `[...]` without whitespace. Stop strings, excluded stop tokens, skipped special tokens and an incomplete final character contribute no visible text. With `skip_special_tokens=false`, names are literal. With one token per event, vLLM can regenerate any unfinished character from the last committed boundary.

The endpoint has no special-token flag. Two cases can be ambiguous:

- A grouped event can commit a trailing name without releasing it. The name could be skipped or it could be delayed literal text, even if the same spelling appeared earlier. The gateway fails the attempt when it cannot tell. A decoder that delays complete text can create this ambiguity even with one token per event.
- At a split character, a slow decoder can drop enough characters to hide a whole name. If keeping and skipping it both explain the continuation, the gateway can fail the attempt. A skipped name between bytes can be removed before decoding the bytes together.

An unavailable or malformed decode, a text conflict, or 32 consecutive incomplete token boundaries also fails verification. If the budget runs out, the client receives an error after the verified prefix. The gateway cannot detect a tokenizer that consistently returns a false decode agreeing with the stream.

## Not promised

- The client's own connection dropping. There is no `Last-Event-ID` resume.
- A gateway crash. Streams on a gateway that dies are lost; a gateway that is drained finishes them (`--shutdown-grace`).
- `n > 1`, beam search, logprobs. The gateway rejects these with 400.
- Parsed tool calls, parsed reasoning, `echo` and `prompt_logprobs`. The gateway returns the model's raw text.
- Structured outputs (`response_format`, required tools) across a splice. vLLM starts the grammar again for every request, so a failure after the first token ends the stream with an error.
- Counters that start again on a new replica. Frequency and presence penalties see only the tokens after the splice, a `bad_words` entry that is split by it is not blocked, and `repetition_detection` counts from zero, so a repeating answer can run longer.
- Moving KV cache between replicas. Parity re-prefills; E2 measures what that costs.

## Definitions

- **Committed token**: a token in a group released with text or a normal finish. A group can end inside a character. Only committed tokens are sent to the client, counted in usage, or included in a resume prompt.
- **Splice**: a new attempt on another replica whose prompt is the original prompt followed by the committed tokens, with `max_tokens` reduced by their number.
- **Retry**: a new attempt before any token is committed. It does not count against the splice budget.
