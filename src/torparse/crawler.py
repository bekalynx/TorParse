"""The fetch worker: claim a site, fetch one page, store it, release the site."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
from dataclasses import dataclass

import psycopg
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from . import budget, frontier
from .blobs import BlobStore
from .fetch import Result, fetch
from .frontier import Claim
from .guard import abuse_reason, decode, strip_embedded_media
from .settings import Settings
from .torpool import TorPool
from .urls import origin

log = logging.getLogger(__name__)
QUARANTINE_PAGES = 3  # flagged pages after which a normal-looking site is blocked


@dataclass(frozen=True)
class Limits:
    concurrency: int = 100
    max_bytes: int = 15_000_000      # as downloaded; embedded images are stripped before storing
    first_byte_s: float = 90
    total_s: float = 180
    lease_s: float = 420             # must exceed total_s plus a Tor health probe
    min_delay_s: float = 5           # between two requests to one site
    max_delay_s: float = 600
    retry_s: float = 60              # first retry; doubles each time
    max_down_s: float = 3 * 86400    # how rarely a dead site is still re-checked
    stop_grace_s: float = 20


def retry_after(value: str | None) -> float:
    return min(float(value), 3600) if value and value.isascii() and value.isdigit() else 0


class Crawler:
    def __init__(self, database_url: str, pool: TorPool, blobs: BlobStore, limits: Limits | None = None,
                 settings: Settings | None = None):
        self.tor, self.blobs, self.lim = pool, blobs, limits or Limits()
        self.db = AsyncConnectionPool(database_url, min_size=1, max_size=10, open=False,
                                      kwargs={"autocommit": True}, check=AsyncConnectionPool.check_connection)
        self.pages = 0
        self.settings = settings  # enables the disk budget
        self.mode: budget.Mode = "ok"
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def run(self, *, max_pages: int | None = None, until_empty: bool = False) -> int:
        """Crawl until stop(); optionally until N fetches or an empty queue."""
        tasks: set[asyncio.Task] = set()
        started = 0
        async with self.db:
            if self.settings:
                await self._check_budget()  # before the first page
            background = [asyncio.create_task(self.tor.monitor()), asyncio.create_task(self._revisit())]
            if self.settings:
                background.append(asyncio.create_task(self._watch_budget()))
            try:
                while not self._stop.is_set() and (max_pages is None or started < max_pages):
                    if len(tasks) >= self.lim.concurrency // (2 if self.mode == "slow" else 1):
                        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED, timeout=1)
                        continue
                    claim = await self._claim() if self.tor.available and self.mode != "paused" else None
                    if claim is None:
                        if until_empty and not tasks and await self._empty():
                            break
                        await self._pause(0.05 if until_empty else 0.5)
                        continue
                    started += 1
                    t = asyncio.create_task(self._handle(claim))
                    tasks.add(t)
                    t.add_done_callback(tasks.discard)
                while tasks and not self._stop.is_set():
                    await asyncio.wait(tasks, timeout=1)
                if tasks:
                    # Whatever does not finish in time is covered by its lease.
                    _, late = await asyncio.wait(tasks, timeout=self.lim.stop_grace_s)
                    for t in late:
                        t.cancel()
                    await asyncio.gather(*late, return_exceptions=True)
            finally:
                for t in background:
                    t.cancel()
        return self.pages

    async def _check_budget(self) -> None:
        async with self.db.connection() as conn:
            row = await (await conn.execute(budget.USAGE_SQL)).fetchone()
        u = await asyncio.to_thread(budget.usage, self.settings, *row)
        mode = u.mode(self.mode)
        if mode != self.mode:
            log.warning("disk budget: %s -> %s (%.1f of %.1f GB used, %.1f GB free on the disk)", self.mode, mode,
                        u.used / budget.GB, u.budget / budget.GB, u.disk_free / budget.GB)
        self.mode = mode

    async def _watch_budget(self) -> None:
        while True:
            await asyncio.sleep(30)
            try:
                await self._check_budget()
            except (psycopg.OperationalError, PoolTimeout, OSError) as e:
                log.error("cannot check the disk budget: %s", e)

    async def _revisit(self) -> None:
        while True:
            try:
                async with self.db.connection() as conn:
                    while n := await frontier.revisit_due(conn):
                        log.info("%d pages are due for another visit", n)
            except (psycopg.OperationalError, PoolTimeout) as e:
                log.error("database unavailable: %s", e)
            await asyncio.sleep(300)

    async def _pause(self, s: float) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), s)
        except TimeoutError:
            pass

    async def _claim(self) -> Claim | None:
        try:
            async with self.db.connection() as conn:
                return await frontier.claim(conn, lease_s=self.lim.lease_s,
                                            min_tier=2 if self.mode == "slow" else 1)
        except (psycopg.OperationalError, PoolTimeout) as e:
            log.error("database unavailable: %s", e)
            await self._pause(2)
            return None

    async def _empty(self) -> bool:
        async with self.db.connection() as conn:
            row = await (await conn.execute(
                "SELECT 1 FROM sites WHERE ready_at IS NOT NULL LIMIT 1")).fetchone()
        return row is None

    async def _handle(self, c: Claim) -> None:
        try:
            await self._process(c)
        except Exception:  # one bad page must never stop the crawl; its lease expires
            log.exception("error handling %s", c.url)

    async def _process(self, c: Claim) -> None:
        inst = self.tor.pick(c.site_id)
        res = await fetch(c.url, inst.proxy, max_bytes=self.lim.max_bytes,
                          first_byte_s=self.lim.first_byte_s, total_s=self.lim.total_s)
        if res.our_fault:
            log.error("this machine is short of resources: %s", res.error)
            async with self.db.connection() as conn:
                await frontier.finish(conn, c, "release", delay_s=30, retry_in_s=30)
            return
        if res.connected:
            self.tor.succeeded(inst)
        elif res.error and await self.tor.at_fault(inst):
            async with self.db.connection() as conn:  # nobody's fault but ours: no penalty
                await frontier.finish(conn, c, "release", delay_s=0, retry_in_s=0)
            return

        blob = None
        if res.body is not None:
            body = strip_embedded_media(res.body)
            if reason := abuse_reason(decode(body, res.content_type)):
                await self._quarantine(c, res, body, reason)
                return
            blob = await asyncio.to_thread(self.blobs.put, body)

        async with self.db.connection() as conn, conn.transaction():
            await frontier.record_fetch(
                conn, c.url_id, blob=blob, status=res.status, final_url=res.final_url,
                content_type=res.content_type or None, truncated=res.truncated, elapsed_ms=res.elapsed_ms,
                proxy=inst.proxy, error=res.error or res.skipped, headers=res.headers or None)
            await self._finish(conn, c, res)
        if blob and not self.blobs.path(blob.sha256).exists():  # thinned at this very moment
            await asyncio.to_thread(self.blobs.put, body)
        if res.redirect_to:
            async with self.db.connection() as conn:
                await frontier.enqueue(conn, [res.redirect_to], source="redirect", parent_id=c.url_id)
        self.pages += 1
        log.info("%s %s %s", res.status or "---", c.url, res.error or res.skipped or f"{len(res.body or b'')} B")

    async def _finish(self, conn: psycopg.AsyncConnection, c: Claim, res: Result) -> None:
        """Turn a result into: what happens to the URL, and when the site is next allowed."""
        lim, jitter = self.lim, random.uniform(0.9, 1.3)
        pace = max(c.pace_s, lim.min_delay_s)
        retry_in = lim.retry_s * 2 ** (c.attempts - 1) * jitter

        if not res.connected and res.error:
            down = min(lim.retry_s * 2 ** min(c.fail_streak, 30), lim.max_down_s) * jitter
            if c.up_origin and c.up_origin != origin(c.url):
                # The site works at another scheme/port, so this address is what is dead.
                await frontier.finish(conn, c, "retry", delay_s=lim.min_delay_s, retry_in_s=retry_in,
                                      error=res.error)
            else:
                # The whole site is unreachable: ask less and less often, but keep its URLs.
                # The URL waits longer than the site, so other URLs get a turn.
                await frontier.finish(conn, c, "release", up=False, delay_s=down, retry_in_s=2 * down,
                                      error=res.error)
        elif res.error or res.status in (408, 429) or (res.status or 0) >= 500:
            pace = min(pace * 2, lim.max_delay_s)  # struggling: slow down
            wait = max(pace * jitter, retry_after(res.headers.get("retry-after")))
            await frontier.finish(conn, c, "retry", up=True, pace_s=pace, delay_s=wait,
                                  retry_in_s=max(retry_in, wait), error=res.error or f"HTTP {res.status}")
        else:
            pace = min(max(lim.min_delay_s, pace * 0.8, 2 * res.first_byte_ms / 1000), lim.max_delay_s)
            await frontier.finish(conn, c, "done", up=True, pace_s=pace, delay_s=pace * jitter, error=res.skipped)

    async def _quarantine(self, c: Claim, res: Result, body: bytes, reason: str) -> None:
        """Keep no content, only a hash for reference.

        The whole site is never visited again if the title says it, if the site had not
        looked normal before, or after a few such pages. Otherwise only this page is
        dropped: one thread on a big forum must not cost the whole forum.
        """
        digest = hashlib.sha256(body).hexdigest()
        async with self.db.connection() as conn, conn.transaction():
            flagged = 0
            if reason == "mentions" and c.status == "up":
                flagged = (await (await conn.execute(
                    "SELECT count(*) FROM fetches f JOIN urls u ON u.id = f.url_id"
                    " WHERE u.site_id = %s AND f.error LIKE 'quarantined page%%'", (c.site_id,))).fetchone())[0]
            whole = reason == "title" or c.status != "up" or flagged + 1 >= QUARANTINE_PAGES
            what = "site" if whole else "page"
            await frontier.record_fetch(conn, c.url_id, status=res.status,
                                        error=f"quarantined {what} {reason} sha256:{digest}")
            if whole:
                await frontier.quarantine(conn, c)
            else:
                pace = max(c.pace_s, self.lim.min_delay_s)
                await frontier.finish(conn, c, "failed", up=True, delay_s=pace, error="quarantined page")
        self.pages += 1
        log.warning("%s quarantined (%s): site %d", what, reason, c.site_id)
