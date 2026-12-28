#!/bin/sh
# Runs the seeded sweep and the mutations of docs/e1.md. Writes one raw file for each.
set -eu
out=${1:?usage: scripts/e1.sh DIRECTORY}
header=$(python3 scripts/evidence.py experiment=E1)
run() {
  log=$out/$1.log
  shift
  echo "$header" >"$log"
  "$@" >>"$log" 2>&1 || {
    cat "$log"
    exit 1
  }
  tail -n 10 "$log"
}
run schedules go test -v -tags parity_e1 ./internal/gateway -run '^TestSchedules$' -count=1 -timeout 12m
run mutations scripts/mutations.sh
