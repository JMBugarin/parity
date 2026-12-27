#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
CGO_ENABLED=0 GOOS=linux go build -o "$tmp/" ./cmd/detsim ./cmd/parity-gateway
docker build -f deploy/local/Dockerfile -t parity:observe "$tmp"
if docker compose version >/dev/null 2>&1; then
  docker compose -p parity-observe -f deploy/observe/compose.yaml up -d
else
  docker-compose -p parity-observe -f deploy/observe/compose.yaml up -d
fi
