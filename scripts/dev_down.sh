#!/usr/bin/env bash
# Stop only what dev_up.sh started.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; DEV="$ROOT/.dev"
for p in "$DEV"/tor*.pid; do [ -f "$p" ] && kill "$(cat "$p")" 2>/dev/null && echo "stopped $(basename "$p" .pid)"; done
if [ -d "$DEV/pgdata" ]; then pg_ctl -D "$DEV/pgdata" -m fast stop 2>/dev/null && echo "postgres stopped"; fi
exit 0
