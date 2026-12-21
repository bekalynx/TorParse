"""The URL queue.

A worker claims a *site* and gets its best URL. Until finish() is called or the
lease expires, nobody else can claim that site, so each site sees at most one
request at a time. A crashed worker needs no cleanup: its URL is still pending.

Relies on READ COMMITTED (the default): each step locks the site row first and
then reads in a new statement, so it sees whatever other sessions committed.
"""
from __future__ import annotations

import asyncio
import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from .blobs import Blob
from .urls import is_media, normalize, onion_of, origin, template

MAX_ATTEMPTS = 4
MATCHED_LINK = 5  # priority of links that mention the target


def clean(v: Any) -> Any:
    """Make remote data storable: PostgreSQL text rejects NUL and lone surrogates."""
    if isinstance(v, str):
        return v.replace("\x00", "\ufffd").encode("utf-8", "replace").decode()
    if isinstance(v, dict):
        return {clean(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


@dataclass(frozen=True)
class Claim:
    url_id: int
    site_id: int
    url: str
    depth: int
    attempts: int
    token: UUID
    status: str = "new"
    fail_streak: int = 0
    pace_s: float = 0
    up_origin: str | None = None


async def enqueue(conn: AsyncConnection, urls: Iterable[str], *, depth: int = 0, priority: int = 0,
                  source: str | None = None, parent_id: int | None = None) -> int:
    """Add URLs within each site's limits; returns how many were new. Invalid, non-onion and media URLs are ignored."""
    by_url = {u: h for raw in urls if (u := normalize(raw)) and (h := onion_of(u)) and not is_media(u)}
    if not by_url:
        return 0
    links = dict.fromkeys(by_url, (depth, priority))
    cur = await conn.execute(
        "SELECT enqueue(%s::text[], %s::text[], %s::text[], %s::smallint[], %s::smallint[], %s, %s)",
        (*enqueue_args(links), source, parent_id))
    return (await cur.fetchone())[0]


def enqueue_args(links: dict[str, tuple[int, int]]) -> tuple[list, ...]:
    """{url: (depth, priority)} as the arrays the SQL function enqueue() takes."""
    return (list(links), [onion_of(u) for u in links], [template(u) for u in links],
            [min(d, 32000) for d, _ in links.values()], [p for _, p in links.values()])


async def claim(conn: AsyncConnection, *, lease_s: float = 300,
                max_attempts: int = MAX_ATTEMPTS, min_tier: int = 1) -> Claim | None:
    """Lease one of the longest-waiting ready sites and return its best URL, or None.

    Pinned sites, then sites about the target go first, but one claim in five starts from the other
    end: unrelated sites still move, and may turn out to be related.

    Use an autocommit connection, so each step commits by itself.
    lease_s must be longer than the slowest possible fetch. Attempts are counted
    here, so a page that keeps killing its worker is eventually given up.
    """
    tiers = (4, 3, 2, 1) if random.random() < 0.8 else (1, 2, 3, 4)
    while True:
        # Choose without locking, then lock just that row. Locking while scanning
        # (the usual SKIP LOCKED queue) can deadlock with enqueue(): rows that fail
        # the recheck stay locked, and SKIP LOCKED still waits on rows updated
        # concurrently. The random pick keeps workers off each other's toes.
        pick = None
        for tier in (t for t in tiers if t >= min_tier):
            pick = await (await conn.execute(
                "SELECT id FROM (SELECT id FROM sites WHERE tier = %s AND ready_at <= now()"
                " ORDER BY ready_at LIMIT 64) t ORDER BY random() LIMIT 1", (tier,))).fetchone()
            if pick:
                break
        if pick is None:
            return None
        async with conn.transaction():
            site = await (await conn.execute(
                "SELECT id FROM sites WHERE id = %s AND ready_at <= now()"
                " FOR NO KEY UPDATE SKIP LOCKED", pick)).fetchone()
            if site is None:  # someone else got it first
                await asyncio.sleep(0.002)
                continue
            site_id = site[0]
            await conn.execute(
                "UPDATE urls SET state = 'failed', last_error = COALESCE(last_error, 'worker died')"
                " WHERE site_id = %s AND state = 'pending' AND attempts >= %s", (site_id, max_attempts))
            row = await (await conn.execute(
                "UPDATE urls SET attempts = attempts + 1 WHERE id = ("
                "  SELECT id FROM urls WHERE site_id = %s AND state = 'pending' AND next_attempt_at <= now()"
                "  ORDER BY priority DESC, depth, id LIMIT 1)"
                " RETURNING id, url, depth, attempts", (site_id,))).fetchone()
            if row is None:
                await _reschedule(conn, site_id)
                continue
            lease = await (await conn.execute(
                "UPDATE sites SET lease_token = gen_random_uuid(),"
                " ready_at = now() + make_interval(secs => %s) WHERE id = %s"
                " RETURNING lease_token, status, fail_streak, pace_s, up_origin", (lease_s, site_id))).fetchone()
            return Claim(row[0], site_id, row[1], row[2], row[3], *lease)


async def finish(conn: AsyncConnection, c: Claim, outcome: Literal["done", "retry", "failed", "release"], *,
                 delay_s: float = 5, retry_in_s: float = 60, error: str | None = None,
                 pace_s: float | None = None, up: bool | None = None,
                 max_attempts: int = MAX_ATTEMPTS) -> bool:
    """Release the site. Returns False, changing nothing, if the lease was lost.

    "release" is a retry that does not count as an attempt. `up` says whether the
    site answered; None means we did not find out.
    """
    if outcome == "retry" and c.attempts >= max_attempts:
        outcome = "failed"
    error = clean(error)
    async with conn.transaction():
        held = await (await conn.execute(
            "SELECT 1 FROM sites WHERE id = %s AND lease_token = %s FOR NO KEY UPDATE",
            (c.site_id, c.token))).fetchone()
        if held is None:
            return False
        if outcome in ("retry", "release"):
            await conn.execute(
                "UPDATE urls SET last_error = %s, next_attempt_at = now() + make_interval(secs => %s),"
                " attempts = attempts - %s WHERE id = %s",
                (error, retry_in_s, int(outcome == "release"), c.url_id))
        else:
            await conn.execute("UPDATE urls SET state = %s, last_error = %s, done_at = now() WHERE id = %s",
                               (outcome, error, c.url_id))
        await conn.execute(
            "UPDATE sites SET allowed_at = now() + make_interval(secs => %s), pace_s = COALESCE(%s, pace_s)"
            " WHERE id = %s", (delay_s, pace_s, c.site_id))
        if up:
            await conn.execute(
                "UPDATE sites SET status = 'up', fail_streak = 0, last_up = now(), up_origin = %s"
                " WHERE id = %s", (origin(c.url), c.site_id))
        elif up is False:
            await conn.execute(
                "UPDATE sites SET fail_streak = fail_streak + 1,"
                " status = CASE WHEN fail_streak + 1 >= 3 THEN 'down' ELSE status END WHERE id = %s",
                (c.site_id,))
        await _reschedule(conn, c.site_id)
    return True


async def quarantine(conn: AsyncConnection, c: Claim) -> None:
    """Stop crawling a site for good, whether or not the lease is still held."""
    async with conn.transaction():
        await conn.execute("UPDATE sites SET status = 'quarantined', lease_token = NULL, ready_at = NULL"
                           " WHERE id = %s", (c.site_id,))
        await conn.execute("UPDATE urls SET state = 'failed', last_error = 'quarantined'"
                           " WHERE site_id = %s AND state = 'pending'", (c.site_id,))


async def revisit_due(conn: AsyncConnection, limit: int = 5000) -> int:
    """Put pages back in the queue when their tier says it is time to look again."""
    async with conn.transaction():
        due = await (await conn.execute(
            "SELECT u.id, u.site_id FROM urls u JOIN sites s ON s.id = u.site_id JOIN tiers t ON t.tier = s.tier"
            " WHERE u.state = 'done' AND u.depth <= 1 AND s.status <> 'quarantined'"
            " AND u.done_at < now() - CASE u.depth WHEN 0 THEN t.revisit_home ELSE t.revisit_depth1 END"
            " LIMIT %s", (limit,))).fetchall()
        if not due:
            return 0
        sites = sorted({s for _, s in due})
        await conn.execute("SELECT 1 FROM sites WHERE id = ANY(%s) ORDER BY id FOR NO KEY UPDATE", (sites,))
        n = (await conn.execute("UPDATE urls SET state = 'pending', attempts = 0, next_attempt_at = '-infinity'"
                                " WHERE id = ANY(%s) AND state = 'done'", ([u for u, _ in due],))).rowcount
        await conn.execute("UPDATE sites SET ready_at = LEAST(ready_at, allowed_at)"
                           " WHERE id = ANY(%s) AND lease_token IS NULL AND status <> 'quarantined'", (sites,))
    return n


async def _reschedule(conn: AsyncConnection, site_id: int) -> None:
    """Drop the lease and set ready_at from the pending URLs. Caller holds the row lock."""
    await conn.execute(
        "UPDATE sites SET lease_token = NULL, ready_at = ("
        "  SELECT GREATEST(min(next_attempt_at), sites.allowed_at) FROM urls"
        "  WHERE site_id = sites.id AND state = 'pending' HAVING count(*) > 0)"
        " WHERE id = %s", (site_id,))


async def record_fetch(conn: AsyncConnection, url_id: int, *, blob: Blob | None = None,
                       status: int | None = None, final_url: str | None = None,
                       content_type: str | None = None, truncated: bool = False,
                       elapsed_ms: int | None = None, proxy: str | None = None,
                       error: str | None = None, headers: dict[str, Any] | None = None) -> int:
    """Log one request and queue its page for parsing. Write the blob file first: a row must never point at nothing."""
    async with conn.transaction():
        if blob:
            await conn.execute(
                "INSERT INTO blobs (sha256, size_raw, size_stored) VALUES (%s, %s, %s)"
                " ON CONFLICT (sha256) DO UPDATE SET thinned_at = NULL", (blob.sha256, blob.size_raw, blob.size_stored))
        row = await (await conn.execute(
            "INSERT INTO fetches (url_id, status, final_url, content_type, blob_sha, truncated,"
            " elapsed_ms, proxy, error, headers) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
            " RETURNING id",
            (url_id, status, clean(final_url), clean(content_type), blob.sha256 if blob else None,
             truncated, elapsed_ms, proxy, clean(error),
             Jsonb(clean(headers)) if headers is not None else None))).fetchone()
        if blob and final_url:
            await conn.execute(
                "INSERT INTO parse_queue AS q (url_id, blob_sha, base_url, content_type, status, first_seen,"
                " last_seen) VALUES (%s, %s, %s, %s, %s, now(), now())"
                " ON CONFLICT (url_id, blob_sha) DO UPDATE SET last_seen = now()",
                (url_id, blob.sha256, clean(final_url), clean(content_type), status))
    return row[0]
