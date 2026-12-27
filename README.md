# Parity

[![ci](https://github.com/JMBugarin/parity/actions/workflows/ci.yml/badge.svg)](https://github.com/JMBugarin/parity/actions/workflows/ci.yml)

A Go gateway for vLLM that keeps a streaming response going when the replica serving it dies. It resends the prompt plus the tokens already sent to a healthy replica and splices the continuation into the same client stream.

Run the [continuity tests and local Kubernetes demo](docs/e1.md). See [docs/guarantees.md](docs/guarantees.md) for what it promises and [docs/evidence/M0](docs/evidence/M0/VERIFICATION.md) for the endpoint checks.

## What a failover looks like

In a [local detsim run](docs/e1.md#observe-a-failover), 168 requests completed with
80 resets and 24 stalls. Both gateway continuity counters stayed at zero. These
counters cover text conflicts and usage mismatches. The separate seeded test
checks the complete token sequence.

![One client request with two upstream attempts in Jaeger](docs/evidence/E1/trace.png)

![Grafana during the 168-request local run](docs/evidence/E1/dashboard.png)

## Pinned versions

| Component | Version |
|---|---|
| vLLM | v0.34.0 (`--enable-scale-out`: `/v1/chat/completions/render`, `/inference/v1/generate`, `/inference/v1/abort_requests`) |
| llm-d-inference-sim | v1.0.2 |
| Go | 1.27.4 |

## License

MIT
