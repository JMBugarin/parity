# Guarantees (v0)

What Parity promises a client, under which conditions, and what it does not promise. v0 is the target from the spec. [E1](e1.md) uses a deterministic engine, not a model.

| Property | Promise | Conditions | Evidence |
|---|---|---|---|
| Continuity | One SSE stream per request, with no lost, duplicated or reordered tokens. After a verified resume, the text agrees with the visible decode under the rules below. | `n = 1`, at most 2 failovers (`--max-splices`), within the request deadline | E1 |
| Identity | The resumed answer has the same token IDs and text as the uninterrupted one. Request IDs, event boundaries and the usage block can differ. | Greedy decoding, no frequency or presence penalties, the same image, flags and attention backend on every replica, batch invariance on. | [M1](evidence/M1/VERIFICATION.md) on a CPU, one request at a time. [E3](e3.md) on a GPU: 30 of 30 killed streams and all 1,200 replays had identical token IDs with batch invariance on. With it off, most were not. |
| Sampled decoding | Continuity only. The continuation is a valid sample, not the same one, because a seeded RNG restarts at the splice. | `temperature > 0` | E1 |
| Stop strings | Enforced at the gateway, so a stop string that straddles a splice still stops the stream. | Always. Engines get `stop_token_ids` only. | E1 |
| Endings | A `finish_reason` is sent only when an engine or a stop string ended the answer. Any other end is an HTTP error, or an error event if output has started. | Always | E1 |
| Usage | `prompt_tokens` is the original prompt and `completion_tokens` counts every token sent. Re-prefilled tokens are reported separately (`usage.parity.reprefill_tokens`). | Always | E1 |
| Cancellation | A client disconnect aborts the upstream request. A replica abandoned after a stall is aborted before the stream resumes elsewhere. | Best effort if that replica is unreachable | E1 |

## Text after a resume

Verification requires `--verify-splice=true`, matching tokenizers and a working `/v1/completions/derender`. The engine applies its own rules for special tokens. A literal name stays visible even next to a skipped token with the same name. Unfinished characters remain buffered, and excluded stop tokens contribute no text.

The gateway rejects a decode that contradicts the accepted prefix or, during split-character repair, cannot explain the replica's nonempty text. A failed or malformed call also ends the attempt. A false decode that contradicts neither source cannot be detected. In particular a silent replica gives no independent check on a new delta. At a clean boundary or once the replica catches up, the gateway trusts its normal text stream.

In splice mode, replica selection and health probes share one `PickWait` budget across render and generation retries. Each committed token renews it. Time spent rendering or generating does not count against it. The request deadline still applies. If no replica recovers, the client receives an error.

## Not promised

- The client's own connection dropping. There is no `Last-Event-ID` resume.
- All engines stopping at nearly the same time. A stream waits up to 2 s for one of them to pass its health check. It ends with an error if none does, or if it has used its two failovers. A new request waits as long before it gets an HTTP 502 or 503. [E4](e4.md) tests this with two engines that stop within 2 s.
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
