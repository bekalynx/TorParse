#!/usr/bin/env bash
# Install or upgrade TorParse with Docker. Everything (Python, Tor, PostgreSQL) is
# inside the containers; on the host only this folder is used.
#
#   ./setup.sh           build, then start
#   ./setup.sh --test    build and run the tests first, then start
set -euo pipefail
cd "$(dirname "$0")"

[ "$(id -u)" != 0 ] || { echo "Run this as your normal user, not with sudo."; exit 1; }
if ! command -v docker >/dev/null || ! docker compose version >/dev/null 2>&1; then
  echo "Docker with Compose is missing. On Ubuntu an admin can install it with:"
  echo "  sudo apt install docker.io docker-compose-v2"; exit 1
fi
docker info >/dev/null 2>&1 || {
  echo "You may not use Docker yet. An admin can allow it with:  sudo usermod -aG docker $(id -un)"
  echo "(then log out and in again)"; exit 1; }

if [ ! -f .env ]; then
  umask 077
  cat > .env <<CONF
# TorParse settings. After a change run ./setup.sh again.
DISK_BUDGET_GB=60
# crawling pauses when the disk has less free space than this, whoever filled it
MIN_FREE_GB=20
CONCURRENCY=100
PARSE_WORKERS=8
DATA_DIR=./data
# generated, do not change after the first start
RUN_UID=$(id -u)
RUN_GID=$(id -g)
DB_PASSWORD=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
CONF
  umask 022
  echo "created .env"
fi
if ! grep -q '^SNAPSHOT_PASSWORD=.' .env; then
  printf '\nSNAPSHOT_PASSWORD=%s\n' "$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" >> .env
fi
DATA_DIR="$(sed -n 's/^DATA_DIR=//p' .env)"; DATA_DIR="${DATA_DIR:-./data}"
# Create the folders first, or Docker would create them as root.
mkdir -p "$DATA_DIR"/{analysis,postgres,torparse,tor1,tor2,tor3,tor4}
mkdir -p "$DATA_DIR/torparse/blobs" "$DATA_DIR/analysis"/{snapshots,cleaned,dedup,datasets,reports}
chmod 700 "$DATA_DIR" "$DATA_DIR"/*/

docker compose build migrate analysis
if [ "${1:-}" = "--test" ]; then
  docker compose build test
  ok=0; docker compose run --rm test || ok=$?
  docker compose --profile test rm -sf testdb >/dev/null 2>&1 || true
  [ "$ok" = 0 ] || { echo "Tests failed: not starting. Please keep the output above."; exit 1; }
fi
docker compose up -d --remove-orphans
echo
echo "TorParse is running. Tor needs about a minute. Next:"
echo "  ./tp check                     are the database and Tor working?"
echo "  ./tp target add kazakhstan     what to look for"
echo "  ./tp seed                      find starting points"
echo "  ./tp status                    progress;  ./tp health  lists problems"
