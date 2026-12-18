import asyncio
import random
import signal
import subprocess
import sys
from collections import Counter

import psycopg
import pytest
from psycopg import AsyncConnection

from torparse.blobs import BlobStore
from torparse.db import migrate
from torparse.frontier import claim, enqueue, finish, record_fetch


def host(i: int) -> str:
    n, s = i, ""
    while len(s) < 56:
        s, n = "abcdefghijklmnopqrstuvwxyz234567"[n % 32] + s, n // 32
    return s + ".onion"


def db_test(fn):
    """Run an async test with one autocommit connection."""
    def wrapper(fresh_db):
        async def go():
            async with await AsyncConnection.connect(fresh_db, autocommit=True) as conn:
                await fn(conn, fresh_db)
        asyncio.run(go())
    wrapper.__name__ = fn.__name__
    return wrapper


async def one(conn, q, *a):
    return (await (await conn.execute(q, a)).fetchone())[0]


def test_migrate_twice_is_noop(fresh_db):
    with psycopg.connect(fresh_db) as conn:
        assert migrate(conn) == []


@db_test
async def test_enqueue_dedups_and_refuses_clearnet(conn, _):
    u = f"http://{host(1)}/"
    assert await enqueue(conn, [u, u + "#x", "https://example.com/", "junk"]) == 1
    assert await enqueue(conn, [u]) == 0


@db_test
async def test_one_claim_per_site_then_politeness(conn, _):
    h = host(1)
    await enqueue(conn, [f"http://{h}/1", f"http://www.{h}/2"])
    c = await claim(conn)
    assert await claim(conn) is None                         # subdomain shares the lease
    assert await finish(conn, c, "done", delay_s=0.3)
    await enqueue(conn, [f"http://{h}/3"])
    assert await claim(conn) is None                         # new URLs do not bypass the delay
    await asyncio.sleep(0.35)
    assert (await claim(conn)).url_id != c.url_id


@db_test
async def test_retry_backoff_does_not_block_new_urls(conn, _):
    h = host(1)
    await enqueue(conn, [f"http://{h}/bad"])
    await finish(conn, await claim(conn), "retry", delay_s=0, retry_in_s=3600, error="timeout")
    assert await claim(conn) is None
    await enqueue(conn, [f"http://{h}/new"])
    assert (await claim(conn)).url.endswith("/new")


@db_test
async def test_retry_gives_up(conn, _):
    await enqueue(conn, [f"http://{host(1)}/"])
    for _ in range(4):
        await finish(conn, await claim(conn), "retry", delay_s=0, retry_in_s=0, error="timeout")
    assert await claim(conn) is None
    assert await one(conn, "SELECT state || ':' || last_error FROM urls") == "failed:timeout"


@db_test
async def test_late_worker_cannot_release_someone_elses_lease(conn, _):
    await enqueue(conn, [f"http://{host(1)}/"])
    old = await claim(conn, lease_s=0)
    new = await claim(conn)
    assert new.url_id == old.url_id
    assert not await finish(conn, old, "failed")
    assert await finish(conn, new, "done")
    assert await one(conn, "SELECT state FROM urls") == "done"


@db_test
async def test_page_that_kills_workers_is_given_up(conn, _):
    await enqueue(conn, [f"http://{host(1)}/"])
    for _ in range(4):
        assert await claim(conn, lease_s=0)
    assert await claim(conn, lease_s=0) is None
    assert await one(conn, "SELECT last_error FROM urls") == "worker died"


@db_test
async def test_kill_9_returns_url_to_queue(conn, url):
    await enqueue(conn, [f"http://{host(1)}/"])
    code = f"""
import asyncio, os, signal
from psycopg import AsyncConnection
from torparse.frontier import claim
async def go():
    c = await AsyncConnection.connect({url!r}, autocommit=True)
    assert await claim(c, lease_s=1)
    os.kill(os.getpid(), signal.SIGKILL)
asyncio.run(go())
"""
    p = await asyncio.to_thread(subprocess.run, [sys.executable, "-c", code])
    assert p.returncode == -signal.SIGKILL
    assert await claim(conn) is None
    await asyncio.sleep(1.1)
    assert (await claim(conn)).attempts == 2


@db_test
async def test_record_fetch(conn, _):
    import tempfile
    await enqueue(conn, [f"http://{host(1)}/"])
    c = await claim(conn)
    with tempfile.TemporaryDirectory() as d:
        blob = BlobStore(d).put(b"<html>")
    for _ in range(2):
        await record_fetch(conn, c.url_id, blob=blob, status=200, headers={"server": "nginx"})
    assert await one(conn, "SELECT count(*) FROM fetches") == 2
    assert await one(conn, "SELECT count(*) FROM blobs") == 1


@db_test
async def test_hostile_text_is_storable(conn, _):
    await enqueue(conn, [f"http://{host(1)}/"])
    c, bad = await claim(conn), "x\x00\ud800"
    await record_fetch(conn, c.url_id, error=bad, final_url=bad, content_type=bad, headers={bad: [bad]})
    assert await finish(conn, c, "retry", error=bad)


@pytest.mark.heavy
@db_test
async def test_20_parallel_workers(conn, url):
    """Workers claim, discover overlapping links and finish, all at once."""
    sites, pages = 40, 25
    everything = [f"http://{host(s)}/{p}" for s in range(sites) for p in range(pages)]
    await enqueue(conn, everything[::pages])
    seen, active, overlaps = Counter(), set(), []

    async def worker(n):
        rnd = random.Random(n)
        async with await AsyncConnection.connect(url, autocommit=True) as c:
            while sum(seen.values()) < len(everything):
                got = await claim(c)
                if got is None:
                    await asyncio.sleep(0.005)
                    continue
                if got.site_id in active:
                    overlaps.append(got)
                active.add(got.site_id)
                seen[got.url] += 1
                s, p = divmod(everything.index(got.url), pages)
                found = [everything[s * pages + min(p + 1, pages - 1)], *rnd.sample(everything, 10)]
                rnd.shuffle(found)
                await enqueue(c, found)
                active.discard(got.site_id)
                assert await finish(c, got, "done", delay_s=0)

    async with asyncio.timeout(60):
        await asyncio.gather(*(worker(n) for n in range(20)))
    assert not overlaps
    assert set(seen) == set(everything) and set(seen.values()) == {1}
    assert await one(conn, "SELECT count(*) FROM sites WHERE ready_at IS NOT NULL OR lease_token IS NOT NULL") == 0


@pytest.mark.heavy
@db_test
async def test_claim_and_enqueue_do_not_deadlock(conn, url):
    """Many workers linking to the same few sites. Any deadlock raises."""
    async def worker(n):
        rnd = random.Random(n)
        async with await AsyncConnection.connect(url, autocommit=True) as c:
            for _ in range(25):
                got = await claim(c, lease_s=0.2, max_attempts=1000)
                await enqueue(c, [f"http://{host(rnd.randrange(60))}/{rnd.random()}" for _ in range(15)])
                if got:
                    await finish(c, got, "done", delay_s=0)

    async with asyncio.timeout(120):
        await asyncio.gather(*(worker(n) for n in range(30)))
