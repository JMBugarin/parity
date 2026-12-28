# Design

Parity sits between OpenAI-compatible clients and vLLM replicas. It applies the chat template once, then drives generation through vLLM's token-in/token-out API, so a stream can continue on another replica from exactly the tokens the client already has.

```
            ┌──────────────────────── parity-gateway ─────────────────────────────┐
client ─SSE─▶ /v1/chat/completions ─▶ render once (chat template → prompt IDs)     │
            │        │                                                            │
            │        ▼                                                            │
            │  attempt k: POST /inference/v1/generate {token_ids, sampling_params,│
            │             stream, output_mode:"text"}  ──▶ replica A              │
            │        │  chunks: {token_ids[], text}                               │
            │        ▼                                                            │
            │  splice state: committed IDs · tentative IDs · sent text · budget   │
            │        │  failure? reset / EOF without finish / 5xx / stall / drain │
            │        ▼                                                            │
            │  abort A → pick B → generate {prompt ++ committed,                  │
            │            max_tokens − len(committed)} → verify text → resume      │
            └──────────── metrics · traces · gateway-side stop strings ───────────┘
```

Code: `internal/gateway` (HTTP), `internal/splice` (per-request state), `internal/upstream` (vLLM client), `internal/balance` (replicas), `internal/obs`.

## Request lifecycle

1. **Validate.** A body that is not a JSON object, `n > 1`, beam search and logprobs are rejected with 400. A body over 8 MiB gets 413, and one that does not arrive in time gets 408.
2. **Render once.** The client body goes to `POST /v1/chat/completions/render` on any replica, with `stream: false`. The result has the prompt token IDs and the resolved `sampling_params` (`max_tokens`, `stop`, temperature, seed). A failed render is retried on another replica; a 4xx is returned to the client. llm-d's simulator returns only the token IDs. The gateway then takes the sampling parameters from the request, and answers 400 if the request has a field that it cannot carry over.
3. **Attempts.** Each attempt is one `POST /inference/v1/generate` with `stream: true`, `output_mode: "text"`, `stream_options.include_usage`, and:
   - `token_ids` = prompt ++ committed tokens;
   - `max_tokens` = original − committed, `min_tokens` reduced the same way;
   - `stop` removed and `output_text_buffer_length: 0`, because stop strings are enforced by the gateway;
   - `X-Request-Id: <session>-a<k>`, `X-Parity-Attempt: k`, and `traceparent`. `<session>` is the client's own `X-Request-Id` plus a random suffix, so two requests that share an ID cannot abort each other. vLLM's engine ID becomes `generate-tokens-<session>-a<k>`, which is what abort needs.
4. **Stream.** Each chunk's tokens are committed or held (below), committed text goes through the stop matcher and on to the client as an OpenAI `chat.completion.chunk`. With `return_token_ids` the chunk carries the committed IDs too.
5. **End.** Only a `finish_reason` of `stop`, `length` or `repetition` (from vLLM's `repetition_detection`), or a stop string, ends the request normally. The gateway sends the finish chunk, a usage chunk (with `usage.parity`: re-prefilled tokens, failovers, attempts) and `[DONE]`.

Response headers are delayed until the first committed output, so a request that fails before any token still gets a real HTTP status (502, 503 or 504) rather than a 200 followed by an error event.

## The commit rule

vLLM's text mode releases text only at token boundaries where the decoded string is complete: a token that ends inside a multi-byte character streams with `text: ""`, and the character arrives with the token that completes it (`docs/evidence/M0`). So:

- A token whose chunk carries text is fully reflected in the text sent. It is **committed**: sent to the client (with its ID), counted in usage, and part of any resume prompt.
- A token whose chunk has no text is **tentative**. It is held until a later chunk carries text, or the stream ends normally.
- On a failure, which includes a `finish_reason` of `abort` or `error`, tentative tokens are dropped. The resume prompt ends on a clean character boundary, and the new replica regenerates the dropped tokens.

This matters because of what vLLM v0.34.0 does with a prompt that ends mid-character: its detokenizer primes `DecodeStream` with the whole prompt in one step, and when that step ends in U+FFFD it never sets the prefix, so the first emission after it is the decode of the **entire prompt**. A naive splice (commit every token on arrival) leaks the prompt into the client stream whenever a failure lands inside 🦊 or 日本. detsim reproduces this detokenizer, and the `naive-text` mutation shows the checker catching it.

## Splice-time verification

The commit rule rests on an engine property. To keep the gateway safe against engines that hold text back for other reasons (vLLM does for engine-side stop strings), every splice checks the text with the new replica's `/detokenize`:

- decode(prompt tail ++ committed) − decode(prompt tail) is compared with the text already accepted. The prompt tail gives tokenizers that drop a leading space at sequence start the same context they have mid-stream.
- **Equal**: nothing to do. This is the normal case on vLLM.
- **Longer, same prefix**: the old replica held text it never sent. The missing suffix is emitted (through the stop matcher) before the new replica's first text, without the names of special tokens.
- **Ends in U+FFFD**: the resume prompt ends inside a character (possible with multi-token chunks). See below.
- **Conflict**: counted in `parity_continuity_violations_total{kind="text_conflict"}`. The engine's text is used as is, unless the resume prompt also ends inside a character. Then the attempt fails.
- **No answer**: the attempt fails. A resume point that was not checked could put the prompt into the client's stream. An engine without `/detokenize` needs `--verify-splice=false`, which is safe only if it sends one token per event.

`/detokenize` does not skip special tokens, while streamed text does. So the comparison leaves out names of the form `<...>` and `[...]` if the texts only match without them, and never adds such a name as held text. vLLM holds back no other text, because the gateway keeps stop strings to itself.

The check runs concurrently with the new attempt's prefill and is awaited before its first chunk is processed, even if that chunk is only a finish.

### Resuming inside a character

The new replica's own text is wrong at first, in a way that depends on its detokenizer (`docs/evidence/M0`). vLLM's fast one sends the whole prompt before the new text. Its slow one drops the character. So the gateway sends the decode of the tokens instead, and uses the replica's text only to see how much of that decode is out. The replica's text must be one of:

- the decoded text itself,
- the whole prompt and then the decoded text,
- the decoded text without its first characters, at most as many as the prompt has after the text already sent.

The decode stops at the last token that ends a character, and it leaves out the stop token unless the request has `include_stop_str_in_output`, because vLLM sends neither.

When a character repeats, several of these can fit, for example one 🦊 out of two. The gateway then sends what all of them share, and the next chunk or the finish decides. Once the replica's place is clear, its text is used as it is. An attempt whose text fits none of these fails, and so does one that finishes with text missing.

The attempt also fails if a special token stands between the text sent and the unfinished character. The decode then cannot show whether its name belongs to the text.

## Failure detection

| Signal | Reason label | Before first committed token | After |
|---|---|---|---|
| Connection reset or truncated event (`sse.ErrTruncated`) mid-stream | `reset` | retry | splice |
| EOF or `[DONE]` without `finish_reason` | `eof` | retry | splice |
| Connection refused, HTTP 5xx, 408, 429 when starting an attempt | `connect`, `5xx` | retry | splice |
| `data: {"error": …}` event | `error_event` | retry | splice |
| `finish_reason: "abort"` or `"error"` the gateway did not ask for | `engine_abort`, `engine_error` | retry | splice |
| No token within the first-token timeout, or no event within the stall timeout | `stall` | retry | splice |
| More tokens than `max_tokens` allows | `overrun` | retry | splice |
| The splice-time check fails | `verify` | — | splice |
| Replica leaves the ready set or turns terminating | `drain` | retry after `--drain-grace` | splice after `--drain-grace` |
| HTTP 4xx | — | returned to the client | — |

The **stall timeout** is 10× the replica's inter-token p99 (rolling 512 gaps), clamped to `[--stall-min, --stall-max]` (100 ms – 2 s), and `--stall-max` until 32 gaps have been seen. The first token has `--first-token-timeout` (30 s) from dispatch, response headers included, since prefill of a long prompt is not a stall. The watchdog runs only while the reader is waiting on the network, not while the session is blocked writing to a slow client, so client backpressure cannot cause a false stall.

**Budgets.** At most `--max-retries` (2) retries before the first committed token and `--max-splices` (2) splices after it. Zero turns either off. A structured output gets no splice, because vLLM would start its grammar again and a second document would follow the first part. A spent budget ends the stream with an SSE error event (or an HTTP error if nothing was sent). So does a failure after the last allowed token, because whether the engine meant `stop` or `length` is then unknown. Nothing is resent after a normal end. A stream on a draining replica stays there if its budget is spent or no other replica is up.

**Deadline.** `--request-timeout` (10 min) covers a request from its headers to its last byte. It is also set on the connection, so a client that stops sending or reading cannot hold a handler. Work stops up to 1 s earlier, which leaves time to send a 504, or an error event and `[DONE]` if output has started.

## Fencing and aborts

Every attempt has its own reader goroutine, which forwards chunks tagged with the attempt number into the session's single event channel. The session drops chunks from any attempt but the current one. Abandoning an attempt cancels its HTTP request (vLLM aborts requests whose client disconnects) and, depending on the reason:

- `stall`, `drain`: `POST /inference/v1/abort_requests` to the old replica, awaited for at most `--abort-timeout` (250 ms) **before** the new attempt starts. A slow replica that was only stalling would otherwise keep generating.
- `reset`, `eof`, `overrun`, `verify`: the same abort in the background. For the first two, a middlebox may have cut a connection to a live engine.
- stop string matched, client cancelled, deadline passed: abort in the background; the request is over.

A finished attempt's reader drains the rest of the body (usage and `[DONE]`) so the connection is reused.

The fence is for events that arrive after their attempt has ended: chunks of a draining replica that are already in the channel, and the `[DONE]` after a `finish_reason` of `abort`. A stalled attempt sends nothing more, because the watchdog has cancelled its request.

## Stop strings

Engines get `stop_token_ids` only. The gateway's `StopMatcher` sees the committed text in order across attempts, holds back the longest suffix that could still become a stop string, and on a match truncates (or keeps the stop string with `include_stop_str_in_output`), finishes with `finish_reason: "stop"` and `stop_reason: <string>`, and aborts the attempt. A stop string half sent by one replica and completed by the next still stops the stream. When several stop strings complete in the same piece of text, the one that ends first wins, then the first in the request's list, as in vLLM. With `min_tokens`, a stop string counts only if it ends after that many tokens. If the last of them comes in the same chunk as later ones, all of that chunk counts, because its text does not show where a token ends.

## Usage

- `prompt_tokens` is the original prompt.
- `completion_tokens` is the number of committed tokens sent, through the chunk that completed a stop string.
- `usage.parity.reprefill_tokens` is the sum of the prompt lengths of every attempt after the first (prompt + committed at that point): the extra prefill failover cost.

## Deliberate bugs

The build tag `parity_mutation` adds seven bugs, one for each rule below. They show that the tests can see a broken rule. `scripts/mutations.sh` reads this table: with the bug, the checker must give this report for this fixture, and streams of the seeded sweep must break a rule.

| Bug | Rule that it breaks | Fixture | Report |
|---|---|---|---|
| `resume-off-by-one` | The resume prompt holds every committed token. Without the last one, the new replica sends it again. | `1:eof@64` | `duplicated: token 63` |
| `no-fence` | Events of an ended attempt are dropped. If not, the `[DONE]` of the aborted attempt also ends the second one. A third attempt starts while the second still sends, so tokens can repeat, and the abort of the second then ends the stream. | `*:drip/1ms;1:abort@99` | `gave up after 2 failovers: engine finished with "abort"` |
| `naive-text` | A token inside a character is not committed. If it is, the new replica sends the prompt to the client. | `1:eof@42` | `whileuser\na story about 🦊` |
| `stop-per-attempt` | The stop matcher keeps its text across attempts. If not, a stop string across the splice does not stop the stream. | `1:eof@31` | `extra_tokens: 88 tokens past the expected 32` |
| `max-tokens-unreduced` | `max_tokens` is reduced by the committed tokens. If not, the new replica sends more tokens than the request allows. | `1:eof@64` | `replica sent 1 tokens with 0 left` |
| `usage-last-attempt` | Usage counts the tokens of all attempts. | `1:eof@64` | `completion_tokens 136 but 200 token ids sent` |
| `no-missing-suffix` | Text that the old replica held back is sent after the splice. If not, a word is missing. | `1:holdback,eof@77` | `got "same語 end in number move their hou" want "same語 end head in number move thei"` |

## Balancing and health

Replicas come from a static list, a headless-service DNS name, or a Service's EndpointSlices (which also report `terminating`, so a pod in its grace period drains instead of disappearing). A replica that stops being ready drains too, and counts as a new one when it comes back. Picks go to ready, healthy, non-draining replicas by least outstanding attempts (or round robin), avoiding replicas that already failed this request. A connection-level failure ejects a replica from new picks for 2 s or until a health probe succeeds; ejection only orders the choice, so a request is never left with nowhere to go while some replica is up. Active probes hit `/health` every second.

## Gateway shutdown

On SIGTERM the gateway fails `/ready`, keeps serving for `--shutdown-delay` (5 s) while load balancers notice, then stops accepting and gives in-flight streams `--shutdown-grace` (120 s) to finish. In Kubernetes, `terminationGracePeriodSeconds` must exceed delay + grace. A gateway crash loses its streams; Parity does not replicate session state.

## Passthrough mode

`--mode passthrough` forwards `/v1/chat/completions` unchanged to one replica and relays the events, retrying only before the response starts. A stream that ends without a finish reason gets an error event before `[DONE]` and counts as failed. It is the baseline a plain load balancer gives, used as the control in E4.

## Tracing and metrics

One span per request (`chat.completions`), a `render` span, and one `upstream.attempt` span per attempt with the replica, resume position and outcome; each splice is a span event. Prometheus metrics are listed in `internal/obs/metrics.go`; the dashboard is `dashboards/parity.json`.
