#!/bin/sh
set -eu
rev=6cc170fcec957148d3adfc7fc9125428b75d2899
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --depth 1 --branch v1.0.2 https://github.com/llm-d/llm-d-inference-sim.git "$tmp/src"
test "$(git -C "$tmp/src" rev-parse HEAD)" = "$rev"
mkdir "$tmp/image"
(cd "$tmp/src" && CGO_ENABLED=0 GOOS=linux go build -o ../image/inference-sim cmd/llm-d-inference-sim/main.go)
docker build -f deploy/sim/Dockerfile -t parity:sim-6cc170f "$tmp/image"
