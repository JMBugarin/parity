#!/bin/sh
set -eu
cluster=${1:-parity-demo}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
CGO_ENABLED=0 GOOS=linux go build -o "$tmp/" ./cmd/detsim ./cmd/parity-gateway
docker build -f deploy/local/Dockerfile -t parity:local "$tmp"
kind load docker-image parity:local --name "$cluster"
kubectl --context "kind-$cluster" apply -k deploy/local
for app in detsim parity-gateway; do
  kubectl --context "kind-$cluster" rollout status "deployment/$app" --timeout=120s
done
