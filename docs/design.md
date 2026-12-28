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

vLLM releases text at token boundaries. An event with no text can carry the first bytes of a character. The gateway holds its IDs as **tentative** until text arrives or the stream ends normally. On failure it discards tentative IDs so the next replica regenerates them. An event that releases text commits the whole group, including any tentative IDs. The client sees those IDs, usage counts them and the next prompt includes them.

With one token per event, a failure leaves a clean boundary. A grouped event can contain both the last complete character and the start of the next one. For example, the IDs for `a`, the first byte of `é` and a skipped special token can arrive together with just `a`. A resume must recover `é` without sending a replacement character or repeating the prompt.

## Splice-time verification

With verification enabled, the gateway sends the committed output IDs to `POST /v1/completions/derender` on the new replica while it prefills the resume prompt. The first call includes up to 16 tokens from the end of the original prompt. The completion request carries the rendered values of `skip_special_tokens` and `spaces_between_special_tokens` when set. The tokenizer can distinguish a special token from ordinary text with the same spelling.

Before processing the first event, the gateway checks that the returned text starts with the text already accepted, including text buffered by the stop matcher. A missing suffix goes through the same matcher. A contradiction, malformed response or failed call ends the attempt. If the decode window ends at a complete character, verification is finished. Even a long continuation then needs only one call.

### Resuming inside a character

When `len(prev_token_ids) > read_offset`, the window still holds part of a character. For each subsequent event the gateway sends just the new IDs and the preceding `stream_state`. It omits a final stop token unless `include_stop_str_in_output` is set. The client receives the complete characters returned by derender, even when the replica sends no text.

The gateway compares the replica's accumulated text with prefixes of the decoded continuation. A fast decoder can repeat the prompt, so its text may end with the accepted text followed by such a prefix. A slow decoder can omit characters, so a prefix may instead end with the replica's text. If nonempty replica text fits neither reading, the attempt fails before that event reaches the client. If only the full continuation fits, the gateway returns to the replica's text on the next event. While several prefixes fit, as with repeated emoji, or the replica stays silent, the gateway continues using derender.

## Upstream connections

The gateway retires idle HTTP connections after four seconds. Configure vLLM with at least five seconds of HTTP keep-alive (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE=5` by default in v0.34.0). If a reused socket closes during a request, Go can replay render, derender and abort. The gateway marks these requests internally without sending an idempotency header. It drops forwarded idempotency keys so a transport retry cannot start generation twice after the server receives the request. With the standard transport, the gateway opens a fresh connection for each subsequent generation attempt, which has its own request ID. Custom transports retain their own connection policy.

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

**Recovery.** Before reusing a replica that failed this request, in `render` or in an attempt, the gateway requires HTTP 200 from `/health`. Each probe has a 100 ms timeout. A failed probe releases the lease and moves that replica behind all unprobed candidates, including temporarily ejected ones, for this recovery round. The gateway waits 50 ms and picks again within the same `PickWait` (two seconds by default) and request deadline. Probes consume no attempt budget. Replicas that have yet to fail this request receive no extra probe.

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
