#!/bin/sh
# Each deliberate bug must fail in the fixture and with the report that
# docs/design.md gives, and must break streams of the seeded sweep.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed -n 's/^| `\([a-z-]*\)` |.* | `\([^`]*\)` | `\([^`]*\)` |$/\1|\2|\3/p' docs/design.md >"$tmp/table"
test "$(wc -l <"$tmp/table")" -eq 7
go test -c -tags 'parity_e1 parity_mutation' -o "$tmp/check" ./internal/gateway
export PARITY_STREAMS="${PARITY_STREAMS:-1000}"

check() {
  PARITY_MUTATION=$1 "$tmp/check" -test.v -test.timeout=5m \
    -test.run='^Test(FailoverFaults|StopStringAcrossSplice|Schedules)$' >"$tmp/log" 2>&1
}
broken() { sed -n 's/.*: \([0-9]* of [0-9]* streams\) break a rule.*/\1/p' "$tmp/log"; }
fail() {
  cat "$tmp/log"
  echo "$1" >&2
  exit 1
}

check '' || fail 'The gateway without a bug fails'
echo "no bug: $(broken)"
while IFS='|' read -r bug fault report; do
  ! check "$bug" || fail "$bug: not detected"
  grep -F "fault \"$fault\": [" "$tmp/log" | grep -qF "$report" || fail "$bug: \"$fault\" does not report $report"
  case $(broken) in '' | '0 '*) fail "$bug: no stream of the sweep breaks a rule" ;; esac
  printf "%s: %s, \"%s\" reports %s\n" "$bug" "$(broken)" "$fault" "$report"
done <"$tmp/table"
