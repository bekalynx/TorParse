"""The disk budget: how much TorParse uses, and what to do when it gets tight."""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psycopg

from .blobs import BlobStore
from .settings import Settings

log = logging.getLogger(__name__)
GB = 1024**3
SLOW, PAUSE, RESUME = 0.80, 0.90, 0.88  # shares of the budget
Mode = Literal["ok", "slow", "paused"]

# Files occupy whole 4 KiB disk blocks.
USAGE_SQL = ("SELECT pg_database_size(current_database()),"
             " COALESCE(sum((size_stored + 4095) / 4096 * 4096), 0)::bigint FROM blobs WHERE thinned_at IS NULL")


@dataclass(frozen=True)
class Usage:
    database: int
    pages: int
    backups: int
    disk_free: int
    budget: int
    min_free: int

    @property
    def used(self) -> int:
        return self.database + self.pages + self.backups

    @property
    def share(self) -> float:
        return self.used / self.budget

    def mode(self, before: Mode = "ok") -> Mode:
        """Paused also when the whole disk is nearly full, whoever filled it."""
        if self.share >= PAUSE or self.disk_free < self.min_free:
            return "paused"
        if before == "paused" and (self.share >= RESUME or self.disk_free < self.min_free * 1.1):
            return "paused"
        return "slow" if self.share >= SLOW or self.disk_free < self.min_free * 1.25 else "ok"


def usage(s: Settings, database: int, pages: int) -> Usage:
    data = Path(s.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    backups = sum(f.stat().st_size for f in (data / "backups").glob("*.dump*"))
    return Usage(database, pages, backups, shutil.disk_usage(data).free, int(s.disk_budget_gb * GB),
                 int(s.min_free_gb * GB))


def measure(conn: psycopg.Connection, s: Settings) -> Usage:
    return usage(s, *conn.execute(USAGE_SQL).fetchone())


# What may go, least valuable first. A page stored under several URLs goes only if
# every use of it qualifies.
_THINNABLE = (
    ("versions between the first and the latest",
     ("SELECT blob_sha FROM (SELECT blob_sha, row_number() OVER (PARTITION BY url_id ORDER BY first_seen) AS a,"
     " row_number() OVER (PARTITION BY url_id ORDER BY last_seen DESC, first_seen DESC) AS d FROM pages) v"
     " GROUP BY blob_sha HAVING bool_and(a > 1 AND d > 1)")),
    ("pages of unrelated sites",
     ("SELECT p.blob_sha FROM pages p JOIN urls u ON u.id = p.url_id JOIN sites s ON s.id = u.site_id"
     " GROUP BY p.blob_sha HAVING bool_and(s.tier = 1 AND p.last_seen < now() - interval '7 days')")),
)


def thin(conn: psycopg.Connection, blobs: BlobStore, need: int, batch: int = 500) -> int:
    """Delete raw pages (never extracted data) until `need` bytes are freed."""
    freed = 0
    for what, query in _THINNABLE:
        shas = [r[0] for r in conn.execute(
            f"SELECT b.sha256 FROM blobs b JOIN ({query}) q ON q.blob_sha = b.sha256"
            " WHERE b.thinned_at IS NULL ORDER BY b.first_seen")]
        before = freed
        for i in range(0, len(shas), batch):
            if freed >= need:
                break
            with conn.transaction():
                # Lock, then check again: the crawler may have just met this page anew.
                conn.execute("SELECT 1 FROM blobs WHERE sha256 = ANY(%s) ORDER BY sha256 FOR UPDATE", (shas[i:i + batch],))
                rows = conn.execute(
                    "UPDATE blobs b SET thinned_at = now() WHERE sha256 = ANY(%s) AND thinned_at IS NULL"
                    " AND NOT EXISTS (SELECT 1 FROM parse_queue q WHERE q.blob_sha = b.sha256)"
                    " RETURNING sha256, size_stored", (shas[i:i + batch],)).fetchall()
                for sha, _ in rows:
                    blobs.delete(sha)
                freed += sum((n + 4095) // 4096 * 4096 for _, n in rows)
        if freed > before:
            log.warning("disk budget: removed raw copies of %s, %.1f MB", what, (freed - before) / 1e6)
    return freed
