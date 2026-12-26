"""Schema migrations and monthly partitions."""
from __future__ import annotations

from datetime import UTC, datetime
from importlib.resources import files

import psycopg
from psycopg import sql

_LOCK = 7_420_001  # advisory lock: only one process migrates at a time


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply pending migrations in one transaction; return the names applied."""
    applied = []
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations ("
                     " name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        scripts = [f for f in files("torparse.migrations").iterdir() if f.name.endswith(".sql")]
        for f in sorted(scripts, key=lambda f: f.name):
            if f.name not in done:
                conn.execute(f.read_text(encoding="utf-8"))
                conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (f.name,))
                applied.append(f.name)
        ensure_partitions(conn)
    return applied


def ensure_partitions(conn: psycopg.Connection, months_ahead: int = 12) -> None:
    """Create `fetches` partitions for this month and the following ones (UTC)."""
    now = datetime.now(UTC)
    first = now.year * 12 + now.month - 1
    for m in range(first, first + months_ahead + 1):
        start, end = (datetime(x // 12, x % 12 + 1, 1, tzinfo=UTC) for x in (m, m + 1))
        conn.execute(sql.SQL(
            "CREATE TABLE IF NOT EXISTS {} PARTITION OF fetches FOR VALUES FROM ({}) TO ({})"
        ).format(sql.Identifier(f"fetches_{start:%Y_%m}"),
                 sql.Literal(start.isoformat()), sql.Literal(end.isoformat())))


def provision_reader(conn: psycopg.Connection, password: str) -> None:
    """Only the migration service has credentials for provisioning this role."""
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_LOCK,))
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='torparse_snapshot'").fetchone():
            conn.execute("CREATE ROLE torparse_snapshot LOGIN")
        verifier = conn.pgconn.encrypt_password(password.encode(), b"torparse_snapshot", b"scram-sha-256")
        conn.execute(sql.SQL("ALTER ROLE torparse_snapshot PASSWORD {}").format(sql.Literal(verifier.decode())))
        conn.execute("ALTER ROLE torparse_snapshot SET default_transaction_read_only = on")
        conn.execute("GRANT USAGE ON SCHEMA public TO torparse_snapshot")
        conn.execute("GRANT SELECT ON snapshot_pages TO torparse_snapshot")
