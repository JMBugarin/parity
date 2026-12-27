#!/bin/sh
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
go test -c -tags parity_mutation -o "$tmp/check" ./internal/gateway
run() {
  "$tmp/check" -test.timeout=30s -test.run='^Test(FailoverFaults|StopStringAcrossSplice)$'
}
PARITY_MUTATION='' run
for mutation in resume-off-by-one no-fence naive-text stop-per-attempt max-tokens-unreduced usage-last-attempt no-missing-suffix; do
  export PARITY_MUTATION="$mutation"
  if run >"$tmp/log" 2>&1 || ! grep -q 'fault ".*": \[' "$tmp/log"; then
    cat "$tmp/log"
    echo "No checker violation for $mutation" >&2
    exit 1
  fi
  echo "$mutation: $(grep -m1 'fault ".*": \[' "$tmp/log" | cut -c1-150)"
done
