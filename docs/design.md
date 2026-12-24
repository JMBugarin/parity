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

1. **Validate.** `n > 1`, beam search and logprobs are rejected with 400.
2. **Render once.** The client body goes to `POST /v1/chat/completions/render` on any replica, with `stream: false`. The result has the prompt token IDs and the resolved `sampling_params` (`max_tokens`, `stop`, temperature, seed). A failed render is retried on another replica; a 4xx is returned to the client.
3. **Attempts.** Each attempt is one `POST /inference/v1/generate` with `stream: true`, `output_mode: "text"`, `stream_options.include_usage`, and:
   - `token_ids` = prompt ++ committed tokens;
   - `max_tokens` = original − committed, `min_tokens` reduced the same way;
   - `stop` removed and `output_text_buffer_length: 0`, because stop strings are enforced by the gateway;
   - `X-Request-Id: <id>-a<k>` (vLLM's engine ID becomes `generate-tokens-<id>-a<k>`, which is what abort needs), `X-Parity-Attempt: k`, and `traceparent`.
4. **Stream.** Each chunk's tokens are committed or held (below), committed text goes through the stop matcher and on to the client as an OpenAI `chat.completion.chunk`. With `return_token_ids` the chunk carries the committed IDs too.
5. **End.** `finish_reason` `stop` or `length` ends the request. The gateway sends the finish chunk, a usage chunk (with `usage.parity`: re-prefilled tokens, failovers, attempts) and `[DONE]`.

Response headers are delayed until the first committed output, so a request that fails before any token still gets a real HTTP status (502/503) rather than a 200 followed by an error event.

## The commit rule

vLLM's text mode releases text only at token boundaries where the decoded string is complete: a token that ends inside a multi-byte character streams with `text: ""`, and the character arrives with the token that completes it (`docs/evidence/M0`). So:

- A token whose chunk carries text is fully reflected in the text sent. It is **committed**: sent to the client (with its ID), counted in usage, and part of any resume prompt.
- A token whose chunk has no text is **tentative**. It is held until a later chunk carries text, or the stream finishes.
- On a failure, tentative tokens are dropped. The resume prompt ends on a clean character boundary, and the new replica regenerates the dropped tokens.

This matters because of what vLLM v0.34.0 does with a prompt that ends mid-character: its detokenizer primes `DecodeStream` with the whole prompt in one step, and when that step ends in U+FFFD it never sets the prefix, so the first emission after it is the decode of the **entire prompt**. A naive splice (commit every token on arrival) leaks the prompt into the client stream whenever a failure lands inside 🦊 or 日本. detsim reproduces this detokenizer, and the `naive-text` mutation shows the checker catching it.

## Splice-time verification

The commit rule rests on an engine property. To keep the gateway safe against engines that hold text back for other reasons (vLLM does for engine-side stop strings), every splice checks the text with the new replica's `/detokenize`:

- decode(prompt tail ++ committed) − decode(prompt tail) is compared with the text already accepted. The prompt tail gives tokenizers that drop a leading space at sequence start the same context they have mid-stream.
- **Equal**: nothing to do. This is the normal case on vLLM.
- **Longer, same prefix**: the old replica held text it never sent. The missing suffix is emitted (through the stop matcher) before the new replica's first text.
- **Ends in U+FFFD**: the resume prompt ends inside a character (possible with multi-token chunks). The new replica's first text chunk, which would repeat the prompt, is replaced with the exact decode of the committed tokens; later chunks are trusted again.
- **Conflict**: counted in `parity_continuity_violations_total{kind="text_conflict"}` and the engine's text is used as is.

`/detokenize` does not skip special tokens, while streamed text does; a special token inside committed output shows up as a conflict, not as wrong text.

The check runs concurrently with the new attempt's prefill and is awaited before its first chunk is processed.

## Failure detection

| Signal | Reason label | Before first committed token | After |
|---|---|---|---|
| Connection reset or truncated event (`sse.ErrTruncated`) mid-stream | `reset` | retry | splice |
| EOF or `[DONE]` without `finish_reason` | `eof` | retry | splice |
| Connection refused, HTTP 5xx, 408, 429 when starting an attempt | `connect`, `5xx` | retry | splice |
| `data: {"error": …}` event | `error_event` | retry | splice |
| `finish_reason: "abort"` or `"error"` the gateway did not ask for | `engine_abort`, `engine_error` | retry | splice |
| No event within the stall timeout | `stall` | retry | splice |
| Replica leaves the ready set or turns terminating | `drain` | — | splice after `--drain-grace` |
| HTTP 4xx | — | returned to the client | — |

The **stall timeout** is 10× the replica's inter-token p99 (rolling 512 gaps), clamped to `[--stall-min, --stall-max]` (100 ms – 2 s), and `--stall-max` until 32 gaps have been seen. The first token waits `--first-token-timeout` (30 s), since prefill of a long prompt is not a stall. The watchdog runs only while the reader is waiting on the network, not while the session is blocked writing to a slow client, so client backpressure cannot cause a false stall.

**Budgets.** At most `--max-retries` (2) retries before the first committed token and `--max-splices` (2) splices after it, all inside `--request-timeout`. A spent budget ends the stream with an SSE error event (or an HTTP error if nothing was sent). Nothing is resent after `finish_reason` `stop` or `length`.

## Fencing and aborts

Every attempt has its own reader goroutine, which forwards chunks tagged with the attempt number into the session's single event channel. The session drops chunks from any attempt but the current one. Abandoning an attempt cancels its HTTP request (vLLM aborts requests whose client disconnects) and, depending on the reason:

- `stall`, `drain`: `POST /inference/v1/abort_requests` to the old replica, awaited for at most `--abort-timeout` (250 ms) **before** the new attempt starts. A slow replica that was only stalling would otherwise keep generating, and its late chunks are exactly the duplicates fencing exists for.
- `reset`, `eof`: the same abort in the background, in case a middlebox cut a connection to a live engine.
- stop string matched, client cancelled: abort in the background; the request is over.

A finished attempt's reader drains the rest of the body (usage and `[DONE]`) so the connection is reused.

## Stop strings

Engines get `stop_token_ids` only. The gateway's `StopMatcher` sees the committed text in order across attempts, holds back the longest suffix that could still become a stop string, and on a match truncates (or keeps the stop string with `include_stop_str_in_output`), finishes with `finish_reason: "stop"` and `stop_reason: <string>`, and aborts the attempt. A stop string half sent by one replica and completed by the next still stops the stream. When several stop strings complete in the same piece of text, the earliest-starting one wins.

## Usage

- `prompt_tokens` is the original prompt.
- `completion_tokens` is the number of committed tokens sent, through the chunk that completed a stop string.
- `usage.parity.reprefill_tokens` is the sum of the prompt lengths of every attempt after the first (prompt + committed at that point): the extra prefill failover cost.

## Balancing and health

Replicas come from a static list, a headless-service DNS name, or a Service's EndpointSlices (which also report `terminating`, so a pod in its grace period drains instead of disappearing). Picks go to ready, healthy, non-draining replicas by least outstanding attempts (or round robin), avoiding replicas that already failed this request. A connection-level failure ejects a replica from new picks for 2 s or until a health probe succeeds; ejection only orders the choice, so a request is never left with nowhere to go while some replica is up. Active probes hit `/health` every second.

## Gateway shutdown

On SIGTERM the gateway fails `/ready`, keeps serving for `--shutdown-delay` (5 s) while load balancers notice, then stops accepting and gives in-flight streams `--shutdown-grace` (120 s) to finish. In Kubernetes, `terminationGracePeriodSeconds` must exceed delay + grace. A gateway crash loses its streams; Parity does not replicate session state.

## Passthrough mode

`--mode passthrough` forwards `/v1/chat/completions` unchanged to one replica and relays the events, retrying only before the response starts. It is the baseline a plain load balancer gives, used as the control in E4.

## Tracing and metrics

One span per request (`chat.completions`), a `render` span, and one `upstream.attempt` span per attempt with the replica, resume position and outcome; each splice is a span event. Prometheus metrics are listed in `internal/obs/metrics.go`; the dashboard is `dashboards/parity.json`.
