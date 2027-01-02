# Parity

[![ci](https://github.com/JMBugarin/parity/actions/workflows/ci.yml/badge.svg)](https://github.com/JMBugarin/parity/actions/workflows/ci.yml)

A Go gateway for vLLM that keeps a streaming response going when the replica serving it dies. It resends the prompt plus the tokens already sent to a healthy replica and splices the continuation into the same client stream.

Run the [continuity tests and local Kubernetes demo](docs/e1.md). See [docs/guarantees.md](docs/guarantees.md) for what it promises and [docs/evidence/M0](docs/evidence/M0/VERIFICATION.md) for the endpoint checks.

## Measured results

On an [NVIDIA A10 with vLLM v0.34.0 and Qwen3-1.7B](docs/e3.md), I killed one of two vLLM
servers in the middle of 60 answers. All 60 finished with all 320 tokens.
With vLLM's batch-invariant mode on, 30 of 30 were the same as the uninterrupted answer,
token for token. With it off, 6 of 30 were. The client waited 70 to 84 ms for the next
token with the mode on. The mode cut throughput by about two thirds.

[CI](https://github.com/JMBugarin/parity/actions/workflows/ci.yml) interrupts 10,000
seeded streams from a deterministic engine and compares every answer with the
uninterrupted one. The same comparison has to catch seven bugs planted in the gateway.
CI also deletes a Kubernetes pod in the middle of a stream, three times.
[E1](docs/e1.md) has the protocol.

Against [vLLM v0.34.0 on a CPU](docs/evidence/M1/VERIFICATION.md), the gateway gave the
same text, token IDs and usage as vLLM's own endpoint in all 730 streams. That test cuts
the connection after every event of an answer.

On a [local Kubernetes cluster](docs/e4.md) with 16 new streams per second and a 10 s
`preStop`, rolling restarts and evictions lost no stream. A SIGKILL of each engine lost
none of 1,263 streams, and 81 of them continued on the other engine. A gateway that only
forwards broke 75 of 1,264 streams under the same kills.

In [480 simulated failovers](docs/e2.md), the median client gap at 8,192 tokens fell from
418–420 ms to 8–9 ms when the replacement had cached the original prompt. The timing
model charges 50 µs per uncached token.

## What a failover looks like

In a [local detsim run](docs/e1.md#observe-a-failover), 168 requests completed with
80 resets and 24 stalls. Both gateway continuity counters stayed at zero. These
counters cover text conflicts and usage mismatches. The separate seeded test
checks the complete token sequence.

![One client request with two upstream attempts in Jaeger](docs/evidence/E1/trace.png)

![Grafana during the 168-request local run](docs/evidence/E1/dashboard.png)

The gateway verifies the committed text on the next replica with `POST /v1/completions/derender`. If a resume splits a UTF-8 character, it uses the returned decoder state until the replica catches up. Before retrying a failed replica, it checks `/health` within the request deadline.

## Pinned versions

| Component | Version |
|---|---|
| vLLM | v0.34.0 (`--enable-scale-out`: `/v1/chat/completions/render`, `/inference/v1/generate`, `/v1/completions/derender`, `/inference/v1/abort_requests`) |
| llm-d-inference-sim | v1.0.2 |
| Go | 1.27.4 |

## License

MIT
