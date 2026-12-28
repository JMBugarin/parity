#!/bin/sh
# Creates a disposable kind cluster for E4, with the DNS cache of EKS.
set -eu
cluster=${1:-parity-e4}
kind create cluster --name "$cluster" --wait 120s
scripts/local.sh "$cluster"
k() { kubectl --context "kind-$cluster" "$@"; }
k apply -f deploy/kind/coredns.yaml
k -n kube-system rollout restart deployment/coredns
k -n kube-system rollout status deployment/coredns --timeout=120s
k apply -k deploy/rolling
for app in detsim parity-gateway; do
  k rollout status "deployment/$app" --timeout=120s
done
k wait --for=condition=Ready pod/parity-client --timeout=180s
