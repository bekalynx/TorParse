import asyncio
import itertools
import time

import psycopg
import pytest
from psycopg import AsyncConnection

from fakeweb import FakeTor, http
from test_frontier import host
from torparse.blobs import BlobStore
from torparse.crawler import Crawler, Limits
from torparse.fetch import Result
from torparse.frontier import enqueue
from torparse.torpool import TorPool

FAST = {"min_delay_s": 0.01, "retry_s": 0.02, "first_byte_s": 2, "total_s": 4, "max_down_s": 0.1}
PROBE = host(999)


def crawl(url, tmp_path, scenario, **limits):
    """Run `scenario(tor, add, make)`; returns a query helper."""
    async def go():
        async with FakeTor() as tor, await AsyncConnection.connect(url, autocommit=True) as conn:
            async def ok(p, w):
                return http("ok")
            tor.sites[PROBE] = ok

            def make(proxies=None, **kw):
                pool = TorPool(proxies or [tor.proxy], probes=(f"http://{PROBE}/",), probe_timeout_s=1,
                               recheck_s=0.1)
                return Crawler(url, pool, BlobStore(tmp_path), Limits(**{**FAST, **limits, **kw}))
            await scenario(tor, lambda *u, **k: enqueue(conn, u, **k), make)
    asyncio.run(asyncio.wait_for(go(), 60))

    def q(sql):
        with psycopg.connect(url) as c:
            return c.execute(sql).fetchall()
    return q


def test_mixed_web(fresh_db, tmp_path):
    good, flaky, broken, other, bad = (host(i) for i in range(5))
    tries = []

    async def scenario(tor, add, make):
        async def s_good(p, w):
            return {"/img": http(b"\x89PNG", ctype="image/png"), "/404": http("no", "404 Not Found"),
                    "/go": http(status="302 Found", Location=f"http://{other}/landing")}.get(p) or http(f"page {p}")

        async def s_flaky(p, w):
            tries.append(time.monotonic())
            return http("busy", "503 Busy") if len(tries) < 3 else http("finally")

        async def s_broken(p, w):
            return http("x", "500 Oops")

        async def s_other(p, w):
            return http("other")

        async def s_bad(p, w):
            return http("<title>child porn</title>")
        tor.sites |= {good: s_good, flaky: s_flaky, broken: s_broken, other: s_other, bad: s_bad}
        assert await add(f"http://{good}/pic.JPG") == 0
        await add(*(f"http://{good}{p}" for p in ("/", "/img", "/404", "/go", "/a")))
        await add(f"http://{flaky}/", f"http://{broken}/", f"http://{bad}/", f"http://{bad}/more")
        await make().run(until_empty=True)
        assert tor.max_active[good] == 1
        assert tor.hosts[bad] == 1
        assert await add(f"http://{bad}/again") == 0
    q = crawl(fresh_db, tmp_path, scenario)

    state = dict(q("SELECT url, state FROM urls"))
    assert state[f"http://{flaky}/"] == "done" and len(tries) == 3
    assert state[f"http://{broken}/"] == "failed"
    assert state[f"http://{other}/landing"] == "done"             # redirect target was queued, then crawled
    assert all(state[f"http://{good}{p}"] == "done" for p in ("/", "/img", "/404", "/go", "/a"))
    assert q(f"SELECT status FROM sites WHERE host = '{bad}'") == [("quarantined",)]
    assert state[f"http://{bad}/more"] == "failed"
    # every stored page is readable, and nothing from the bad site or the image is among them
    store = BlobStore(tmp_path)
    pages = {store.get(r[0]) for r in q("SELECT sha256 FROM blobs")}
    assert b"page /" in pages and b"finally" in pages
    assert not any(b"porn" in p or b"PNG" in p for p in pages)


def test_one_bad_page_does_not_cost_a_normal_site(fresh_db, tmp_path):
    forum, fresh, titled = host(1), host(2), host(3)
    bad = "<p>child porn</p>" * 5

    async def scenario(tor, add, make):
        async def s_forum(p, w):
            return http(bad if p.startswith("/t") else f"thread list {p}")

        async def s_fresh(p, w):
            return http(bad)

        async def s_titled(p, w):
            return http("<title>child porn</title>" if p == "/x" else "fine")
        tor.sites |= {forum: s_forum, fresh: s_fresh, titled: s_titled}
        await add(f"http://{forum}/", *(f"http://{forum}/{p}" for p in ("a", "t1", "b", "t2", "t3", "t4", "c")))
        await add(f"http://{fresh}/", f"http://{fresh}/a", f"http://{titled}/", f"http://{titled}/x",
                  f"http://{titled}/y")
        await make().run(until_empty=True)
    q = crawl(fresh_db, tmp_path, scenario)
    status = dict(q("SELECT host, status FROM sites"))
    assert status == {forum: "quarantined", fresh: "quarantined", titled: "quarantined"}
    state = dict(q(f"SELECT url, COALESCE(last_error, state) FROM urls WHERE url LIKE '%{forum}%'"))
    pages = [state[f"http://{forum}/{p}"] for p in ("t1", "t2", "t3")]
    assert pages.count("quarantined page") == 2 and pages.count("quarantined") <= 1   # third bad page blocks the site
    assert state[f"http://{forum}/"] == "done"
    assert q(f"SELECT count(*) FROM urls WHERE url LIKE '%{fresh}%' AND last_error = 'quarantined page'") == [(0,)]
    assert q(f"SELECT state FROM urls WHERE url = 'http://{titled}/'") == [("done",)]
    errors = [r[0].split(" sha256")[0] for r in q("SELECT error FROM fetches WHERE error LIKE 'quarantined%'")]
    assert sorted(set(errors)) == ["quarantined page mentions", "quarantined site mentions", "quarantined site title"]
    stored = {BlobStore(tmp_path).get(r[0]) for r in q("SELECT sha256 FROM blobs")}
    assert not any(b"porn" in p for p in stored)


def test_dead_site_keeps_urls_and_recovers(fresh_db, tmp_path):
    h = host(1)

    async def scenario(tor, add, make):
        await add(*(f"http://{h}/{i}" for i in range(3)))
        c = make()
        run = asyncio.create_task(c.run(until_empty=True))
        while tor.hosts[h] < 8:                                   # far more failures than MAX_ATTEMPTS
            await asyncio.sleep(0.01)

        async def up(p, w):
            return http("back")
        tor.sites[h] = up
        await run
    q = crawl(fresh_db, tmp_path, scenario)
    assert q("SELECT state, count(*) FROM urls GROUP BY 1") == [("done", 3)]
    assert q("SELECT status, fail_streak FROM sites") == [("up", 0)]


def test_one_dead_port_does_not_block_the_site(fresh_db, tmp_path):
    h = host(1)

    async def scenario(tor, add, make):
        async def site(p, w):
            return http("ok")
        tor.sites[h] = site
        await add(f"https://{h}/", priority=9)                    # plain-HTTP server: TLS always fails
        await add(f"http://{h}/", f"http://{h}/b")
        await make().run(until_empty=True)
    q = crawl(fresh_db, tmp_path, scenario)
    assert dict(q("SELECT url, state FROM urls")) == {
        f"https://{h}/": "failed", f"http://{h}/": "done", f"http://{h}/b": "done"}


def test_broken_tor_is_not_blamed_on_sites(fresh_db, tmp_path):
    hosts = [host(i) for i in range(30)]

    async def scenario(tor, add, make):
        async def site(p, w):
            return http("ok")
        tor.sites |= dict.fromkeys(hosts, site)
        await add(*(f"http://{h}/" for h in hosts))
        tor.broken = True                                         # listening, but no network behind it
        c = make(["socks5h://127.0.0.1:1", tor.proxy], concurrency=3)   # and one that is not running at all
        run = asyncio.create_task(c.run(until_empty=True))
        while c.tor.available:
            await asyncio.sleep(0.01)
        before = sum(tor.hosts[h] for h in hosts)
        await asyncio.sleep(0.5)
        assert sum(tor.hosts[h] for h in hosts) <= before + 3     # crawling paused
        tor.broken = False
        await run
        assert not c.tor.instances[0].healthy and c.tor.instances[1].healthy
    q = crawl(fresh_db, tmp_path, scenario)
    assert q("SELECT state, count(*) FROM urls GROUP BY 1") == [("done", 30)]
    assert q("SELECT count(*) FROM sites WHERE fail_streak > 0 OR status <> 'up'") == [(0,)]


def test_own_shortage_is_not_blamed_on_sites(fresh_db, tmp_path, monkeypatch):
    async def short(url, *_, **__):
        return Result(final_url=url, error="Too many open files", our_fault=True)
    monkeypatch.setattr("torparse.crawler.fetch", short)

    async def scenario(tor, add, make):
        await add(f"http://{host(1)}/")
        c = make()
        run = asyncio.create_task(c.run())
        await asyncio.sleep(0.5)
        c.stop()
        await run
    q = crawl(fresh_db, tmp_path, scenario)
    assert q("SELECT status, fail_streak FROM sites") == [("new", 0)]
    assert q("SELECT state, attempts FROM urls") == [("pending", 0)]
    assert q("SELECT count(*) FROM fetches") == [(0,)]


def test_pace_adapts_and_retry_after_is_honoured(fresh_db, tmp_path):
    h, times = host(1), []

    async def scenario(tor, add, make):
        async def site(p, w):
            times.append(time.monotonic())
            return http("", "429 Slow down", Retry_After="1") if len(times) == 1 else http("ok")
        tor.sites[h] = site
        await add(f"http://{h}/a", f"http://{h}/b")
        await make(min_delay_s=0.1).run(until_empty=True)
    q = crawl(fresh_db, tmp_path, scenario)
    assert times[1] - times[0] >= 1
    assert all(b - a >= 0.09 for a, b in itertools.pairwise(times))
    assert q("SELECT pace_s FROM sites")[0][0] < 0.2             # doubled, then recovering


def test_stop_is_quick_and_loses_nothing(fresh_db, tmp_path):
    async def scenario(tor, add, make):
        async def slow(p, w):
            await asyncio.sleep(30)
        tor.sites |= {host(i): slow for i in range(5)}
        await add(*(f"http://{host(i)}/" for i in range(5)))
        c = make(stop_grace_s=0.2, first_byte_s=60, total_s=60, lease_s=0.5)
        run = asyncio.create_task(c.run())
        while len(tor.requests) < 5:
            await asyncio.sleep(0.01)
        t = time.monotonic()
        c.stop()
        await run
        assert time.monotonic() - t < 2
    q = crawl(fresh_db, tmp_path, scenario)
    assert q("SELECT state, count(*) FROM urls GROUP BY 1") == [("pending", 5)]


@pytest.mark.heavy
def test_200_sites_in_parallel(fresh_db, tmp_path):
    async def scenario(tor, add, make):
        async def site(p, w):
            await asyncio.sleep(0.1)
            return http(f"page {p}")
        hosts = [host(i) for i in range(200)]
        tor.sites |= dict.fromkeys(hosts, site)
        await add(*(f"http://{h}/{i}" for h in hosts for i in range(5)))
        t = time.monotonic()
        await make(concurrency=100).run(until_empty=True)
        assert time.monotonic() - t < 25                          # one by one would take 100 s
        assert set(tor.max_active.values()) == {1}                # never two requests at once to a site
        assert len(tor.requests) == 1000
    q = crawl(fresh_db, tmp_path, scenario)
    assert q("SELECT state, count(*) FROM urls GROUP BY 1") == [("done", 1000)]
