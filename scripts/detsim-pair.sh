#!/bin/sh
set -eu
bin=${1:-bin/detsim}
a= b=
cleanup() {
  if [ -n "$a" ]; then kill "$a" 2>/dev/null || true; fi
  if [ -n "$b" ]; then kill "$b" 2>/dev/null || true; fi
  wait
}
trap cleanup EXIT
trap 'exit 0' INT TERM
replica() {
  exec "$bin" --addr="127.0.0.1:$1" --model=parity --prefix-cache-blocks=2048 \
    --prefill-per-token=50us --itl=5ms
}
replica 18201 &
a=$!
replica 18202 &
b=$!
wait "$a"
