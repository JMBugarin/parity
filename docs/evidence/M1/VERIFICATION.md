# M1: the gateway against a running vLLM

Checked 2026-12-27 with the vLLM v0.34.0 CPU image and Qwen3-0.6B from [M0](../M0/VERIFICATION.md), bf16, greedy decoding.

`TestLiveVLLM` first asks vLLM's own `/v1/chat/completions` for each answer. It then asks the gateway for the same answer and cuts the upstream connection: once without a cut, once after every event, and once more with a second cut one to three events into the next attempt. Text, token IDs, finish reason, stop reason and token counts must all be equal.

| Case | Tokens in the answer | Streams |
|---|---|---|
| Characters of two or three tokens each, 1, 2, 3 and 5 tokens per event (`stream_interval`) | 22 | 47, 25, 17, 11 |
| The same with `skip_special_tokens: false` | 22 | 17 |
| The same with letters between them | 23 | 25 |
| Stop strings: with an emoji, plain, overlapping, after `min_tokens`, kept in the text | 11 to 29 | 201 |
| A stop token, left out and kept in the text | 17 | 74 |
| `max_tokens` from 1 to 21, so some answers end inside a character | 1 to 21 | 203 |

All 620 streams were equal, with 144 retries and 603 splices. 138 of the splices started inside a character ([live.txt](live.txt)).

With `VerifySplice: false` in the test, 15 of the first 100 streams were wrong. vLLM sent the prompt again, and the client got `🪐🧬🫠user\nReply with only these characters: …` in the middle of the answer ([no-check.txt](no-check.txt)).

A structured output is the exception. vLLM starts the grammar again for every request, so the gateway does not continue a cut JSON document. The stream ends with an error (last lines of `live.txt`).

## Run it again

```sh
docker run -d --shm-size=2g -p 8100:8000 vllm/vllm-openai-cpu:v0.34.0 Qwen/Qwen3-0.6B \
  --enable-scale-out --max-model-len 4096 --dtype bfloat16 --served-model-name qwen3-0.6b
PARITY_LIVE=http://127.0.0.1:8100 go test -race -tags parity_live -run TestLiveVLLM -v -timeout 30m ./internal/gateway
```

## What it does not show

- One server plays both replicas. The test covers the splice, not the loss of a pod and not two machines that round differently.
- The gateway sends one request at a time. On a GPU, the other requests in a batch can change the last bits of a logit. [E3](../../e3.md) is for that and has no measurement yet.
- `repetition_detection` is left out. vLLM counts only the tokens of its own request, so a cut answer that repeats itself can run longer.
- With `stream_interval` above 1, vLLM's own endpoint ends a stop string on the exact token. The gateway counts the whole event that completes it, so `token_ids` and `completion_tokens` can have a few tokens more. The text is the same (`TestStopMatcherAgreesWithVLLM`).
