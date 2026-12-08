#!/usr/bin/env bash
# Mengirim N permintaan ke gateway dan menghitung berapa kali tiap replika melayani (LK-10).

set -euo pipefail

N="${1:-30}"
URL="${GATEWAY_URL:-http://localhost:${GATEWAY_PORT:-8080}/invocations}"

echo "Mengirim $N permintaan ke $URL"
for _ in $(seq 1 "$N"); do
  curl -s -D - -o /dev/null -X POST "$URL" \
    -H "Content-Type: application/json" -d @serving/payload.json \
    | grep -i '^x-served-by' | tr -d '\r'
done | sort | uniq -c
