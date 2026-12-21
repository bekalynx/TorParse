"""Housekeeping next to the crawler: disk budget, daily jobs, health alerts."""
from __future__ import annotations

import asyncio
import logging
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from . import budget, db, discover, parser_worker, pins
from .blobs import BlobStore
from .settings import Settings

log = logging.getLogger(__name__)
KEEP_BACKUPS = 2
THIN_TO = 0.78  # share of the budget to get back to


def backup(s: Settings) -> Path:
    """Dump the database, check that the dump is readable, keep the newest few.

    Raw pages are not included: a copy on the same disk would protect nothing.
    """
    folder = Path(s.data_dir) / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.dump.part"):  # left by an interrupted backup
        old.unlink()
    final = folder / f"torparse-{datetime.now(UTC):%Y%m%d-%H%M%S}.dump"
    part = final.with_suffix(".dump.part")
    try:
        subprocess.run(["pg_dump", "-Fc", "-f", str(part), s.database_url], check=True, capture_output=True, text=True)
        subprocess.run(["pg_restore", "--list", str(part)], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"backup failed: {e.stderr.strip()[-300:]}") from e
    part.rename(final)
    for old in sorted(folder.glob("*.dump"))[:-KEEP_BACKUPS]:
        old.unlink()
    return final


def problems(conn: psycopg.Connection, s: Settings) -> list[str]:
    """What a human should look at. Empty = healthy."""
    out = []
    u = budget.measure(conn, s)
    if u.mode() == "paused":
        out.append(f"crawling is paused: using {u.used / budget.GB:.1f} of {s.disk_budget_gb:g} GB,"
                   f" {u.disk_free / budget.GB:.1f} GB free on the disk")
    else:
        stalled = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM sites WHERE ready_at < now() - interval '15 minutes')"
            " AND NOT EXISTS (SELECT 1 FROM fetches WHERE fetched_at > now() - interval '15 minutes')").fetchone()[0]
        if stalled:
            out.append("nothing was fetched for 15 minutes although pages are waiting (crawler or Tor down?)")
        tried, answered = conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE status IS NOT NULL) FROM fetches"
            " WHERE fetched_at > now() - interval '30 minutes'").fetchone()
        if tried >= 200 and answered < 0.15 * tried:
            out.append(f"almost no site answers: {answered} of {tried} in 30 minutes (Tor or crawler trouble?)")
    waiting, failed = conn.execute(
        "SELECT count(*) FILTER (WHERE attempts < %s), count(*) FILTER (WHERE attempts >= %s AND ready_at <= now())"
        " FROM parse_queue", (parser_worker.MAX_ATTEMPTS,) * 2).fetchone()
    if waiting > 20_000:
        out.append(f"{waiting} pages are waiting for the parser (is it running?)")
    if failed > 100:
        out.append(f"{failed} pages could not be parsed")
    late = conn.execute("SELECT name FROM jobs WHERE last_run < now() - interval '3 days' ORDER BY 1").fetchall()
    out += [f"daily job '{name}' has not succeeded for 3 days" for (name,) in late]
    return out


class Maintainer:
    def __init__(self, s: Settings):
        self.s, self.blobs = s, BlobStore(f"{s.data_dir}/blobs")
        self._kinds: set[str] = set()
        self._failed_at: dict[str, float] = {}

    def tick(self, conn: psycopg.Connection) -> None:
        u = budget.measure(conn, self.s)
        if u.mode() != "ok":
            short = max(u.used - THIN_TO * u.budget, u.min_free * 1.3 - u.disk_free)
            budget.thin(conn, self.blobs, int(short))
        self._daily(conn, "partitions", lambda: db.ensure_partitions(conn))
        if u.mode() == "ok":  # a pinned site needs space
            self._daily(conn, "pins", lambda: pins.apply_rule(conn))
        if u.mode() != "paused":
            self._daily(conn, "backup", lambda: backup(self.s))
            self._daily(conn, "seed", lambda: asyncio.run(discover.seed(self.s)))
        self._alert(problems(conn, self.s))

    def _daily(self, conn: psycopg.Connection, name: str, job) -> None:
        if conn.execute("SELECT 1 FROM jobs WHERE name = %s AND last_run > now() - interval '1 day'", (name,)).fetchone():
            return
        if name in self._failed_at and datetime.now(UTC).timestamp() - self._failed_at[name] < 3600:
            return
        try:
            job()
        except psycopg.OperationalError:
            raise
        except Exception:
            log.exception("daily job '%s' failed, trying again in an hour", name)
            self._failed_at[name] = datetime.now(UTC).timestamp()
            return
        conn.execute("INSERT INTO jobs VALUES (%s, now()) ON CONFLICT (name) DO UPDATE SET last_run = now()", (name,))
        log.info("daily job '%s' done", name)

    def _alert(self, found: list[str]) -> None:
        # Compare without numbers, or a changing count would alert every minute.
        kinds = {"".join(c for c in p if not c.isdigit() and c != ".") for p in found}
        if kinds != self._kinds:
            text = "TorParse: " + ("; ".join(found) or "all problems are gone")
            log.warning(text)
            if self.s.alert_command:
                subprocess.run(self.s.alert_command, shell=True, input=text, text=True, timeout=60, check=False)
        self._kinds = kinds


def run(s: Settings, stop: threading.Event) -> None:
    m = Maintainer(s)
    while not stop.is_set():
        try:
            with psycopg.connect(s.database_url, autocommit=True) as conn:
                m.tick(conn)
        except (psycopg.OperationalError, subprocess.TimeoutExpired, OSError) as e:
            log.error("maintenance: %s", e)
        stop.wait(60)
