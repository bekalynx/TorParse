#!/usr/bin/env bash
# Start the local dev services: a private Tor client and a private PostgreSQL.
# Everything lives in .dev/ (gitignored); nothing touches system services.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEV="$ROOT/.dev"
TOR_PORT="${TORPARSE_TOR_PORT:-9060}"
PG_PORT="${TORPARSE_PG_PORT:-5433}"
TOR_COUNT="${TORPARSE_TOR_COUNT:-4}"
mkdir -p "$DEV/run"

# ---- Tor: several independent clients on consecutive ports ----
for i in $(seq "$TOR_COUNT"); do
  port=$((TOR_PORT + i - 1)); dir="$DEV/tor$i"
  mkdir -p "$dir"; chmod 700 "$dir"
  if [ -f "$dir.pid" ] && kill -0 "$(cat "$dir.pid")" 2>/dev/null; then
    echo "tor $i already running on 127.0.0.1:$port"; continue
  fi
  cat > "$dir.torrc" <<RC
SocksPort 127.0.0.1:$port
DataDirectory $dir
PidFile $dir.pid
Log notice file $dir.log
ClientOnly 1
RC
  tor -f "$dir.torrc" --RunAsDaemon 1 >/dev/null
  echo "tor $i started on 127.0.0.1:$port"
done

# ---- PostgreSQL ----
if [ ! -d "$DEV/pgdata" ]; then
  initdb -D "$DEV/pgdata" -U torparse --auth=trust -E UTF8 >/dev/null
  cat >> "$DEV/pgdata/postgresql.conf" <<CONF
listen_addresses = '127.0.0.1'
port = $PG_PORT
unix_socket_directories = '$DEV/run'
shared_buffers = 512MB
CONF
fi
if pg_ctl -D "$DEV/pgdata" status >/dev/null 2>&1; then
  echo "postgres already running"
else
  pg_ctl -D "$DEV/pgdata" -l "$DEV/pg.log" -w start >/dev/null
  echo "postgres started on 127.0.0.1:$PG_PORT"
fi
psql -h 127.0.0.1 -p "$PG_PORT" -U torparse -d postgres -tAc \
  "SELECT 1 FROM pg_database WHERE datname='torparse'" | grep -q 1 || \
  createdb -h 127.0.0.1 -p "$PG_PORT" -U torparse torparse
createdb -h 127.0.0.1 -p "$PG_PORT" -U torparse torparse_test 2>/dev/null || true
echo "DB: postgresql://torparse@127.0.0.1:$PG_PORT/torparse  (tests use torparse_test)"
