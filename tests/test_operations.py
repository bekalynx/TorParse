import asyncio
import subprocess
from dataclasses import replace
from importlib.resources import files

import psycopg
import pytest

from test_frontier import host
from test_parser_worker import add_pages, html
from torparse import budget, maintain, parser_worker
from torparse.blobs import BlobStore
from torparse.budget import GB, Usage
from torparse.settings import load


@pytest.fixture
def settings(fresh_db, tmp_path):
    return replace(load(), database_url=fresh_db, data_dir=str(tmp_path), disk_budget_gb=60, min_free_gb=0)


@pytest.mark.parametrize("used,free,before,want", [
    (10, 100, "ok", "ok"), (49, 100, "ok", "slow"), (55, 100, "slow", "paused"),
    (53, 100, "paused", "paused"), (52, 100, "paused", "slow"),     # resumes a bit lower, no flapping
    (10, 19, "ok", "paused"), (10, 24, "ok", "slow"),               # teammates filled the disk
])
def test_modes(used, free, before, want):
    assert Usage(used * GB, 0, 0, free * GB, 60 * GB, 20 * GB).mode(before) == want


def parse_all(conn, store):
    while parser_worker.step(conn, store):
        pass


def test_thinning_keeps_extracted_data_and_valuable_pages(settings):
    store = BlobStore(f"{settings.data_dir}/blobs")
    a, b = f"http://{host(1)}/", f"http://{host(2)}/"
    versions = [html(1, f"v{i}") for i in range(5)]
    add_pages(settings.database_url, store, {a: versions, b: [html(2), versions[2]]})   # v2 is also b's latest page
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        parse_all(c, store)
        before = c.execute("SELECT count(*) FROM page_entities").fetchone()
        assert budget.thin(c, store, need=10**9) == 2 * 4096
        left = [store.path(s.sha256).exists() for s in map(store_blob, versions)]
        assert left == [True, False, True, False, True]             # first, latest and the shared one stay
        assert c.execute("SELECT count(*) FROM page_entities").fetchone() == before
        assert parser_worker.requeue(c, everything=True) == 5       # thinned pages cannot be parsed again
        parse_all(c, store)
        # The same content turns up again: stored and parseable again.
        add_pages(settings.database_url, store, {a: [versions[1]]})
        parse_all(c, store)
        assert c.execute("SELECT count(*) FROM parse_queue").fetchone() == (0,)
        assert c.execute("SELECT count(*) FROM blobs WHERE thinned_at IS NOT NULL").fetchone() == (1,)


def store_blob(data):
    import hashlib

    from torparse.blobs import Blob
    return Blob(hashlib.sha256(data).digest(), 0, 0)


def test_crawler_pauses_and_slows_down(settings):
    from torparse.crawler import Crawler
    from torparse.frontier import claim, enqueue
    from torparse.torpool import TorPool

    async def go():
        c = Crawler(settings.database_url, TorPool(["socks5h://127.0.0.1:1"]), BlobStore(settings.data_dir),
                    settings=replace(settings, disk_budget_gb=0.001))
        run = asyncio.create_task(c.run())
        await asyncio.sleep(1.5)
        assert c.mode == "paused" and c.tor.instances[0].healthy    # it never even tried to fetch
        c.stop()
        await run
        async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
            assert await claim(conn, min_tier=3) is None            # unknown sites wait while space is tight
            assert await claim(conn) is not None

    async def add():
        async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
            await enqueue(conn, [f"http://{host(1)}/"])
    asyncio.run(add())
    asyncio.run(go())


def test_backup_restores(settings):
    store = BlobStore(f"{settings.data_dir}/blobs")
    add_pages(settings.database_url, store, {f"http://{host(1)}/": [html(1)]})
    files = []
    for i in range(3):
        f = maintain.backup(settings)
        files.append(f.rename(f.with_name(f"torparse-2026010{i + 1}.dump")))
    maintain.backup(settings)
    assert [f.exists() for f in files] == [False, False, True]      # only the newest two are kept
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        c.execute("DROP SCHEMA public CASCADE")
        c.execute("CREATE SCHEMA public")
    subprocess.run(["pg_restore", "--clean", "--if-exists", "-d", settings.database_url, str(files[2])], check=True)
    with psycopg.connect(settings.database_url) as c:
        assert c.execute("SELECT count(*) FROM urls").fetchone() == (1,)
        assert c.execute("SELECT count(*) FROM parse_queue").fetchone() == (1,)


def test_failed_backup_leaves_nothing(settings):
    with pytest.raises(RuntimeError, match="backup failed"):
        maintain.backup(replace(settings, database_url="postgresql://torparse@127.0.0.1:1/none"))
    assert not list((maintain.Path(settings.data_dir) / "backups").iterdir())


def test_housekeeping(settings, tmp_path, monkeypatch):
    runs, alerts = [], tmp_path / "alerts"
    monkeypatch.setattr(maintain, "backup", lambda s: runs.append("backup"))

    async def no_seed(s):
        runs.append("seed")
        raise OSError("ahmia is down")
    monkeypatch.setattr(maintain.discover, "seed", no_seed)
    m = maintain.Maintainer(replace(settings, alert_command=f"cat >> {alerts}; echo >> {alerts}"))
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        for _ in range(3):
            m.tick(c)
        assert runs == ["backup", "seed"]                           # daily; a failed job waits an hour
        assert not alerts.exists()
        c.execute("INSERT INTO sites (host, ready_at) VALUES ('x', now() - interval '1 hour')")
        m.tick(c)
        m.tick(c)
        c.execute("DELETE FROM sites")
        m.tick(c)
    lines = alerts.read_text().splitlines()
    assert len(lines) == 2 and "nothing was fetched" in lines[0] and "gone" in lines[1]


def test_repair_of_sites_blamed_for_our_shortage(settings):
    sql = (files("torparse.migrations") / "0007_repair_open_files.sql").read_text()
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        def site(name, error, status, state="pending", last_up=None):
            s = c.execute("INSERT INTO sites (host, status, fail_streak, last_up, ready_at, allowed_at)"
                          " VALUES (%s, %s, 9, %s, now() + interval '2 days', now() + interval '2 days') RETURNING id",
                          (name, status, last_up)).fetchone()[0]
            u = c.execute("INSERT INTO urls (site_id, url, state, attempts, last_error, next_attempt_at)"
                          " VALUES (%s, %s, %s, 4, %s, now() + interval '4 days') RETURNING id",
                          (s, name, state, error)).fetchone()[0]
            c.execute("INSERT INTO fetches (url_id, error) VALUES (%s, %s)", (u, error))
        ours = "ConnectError: [Errno 24] Too many open files"
        site("never", ours, "down")
        site("was_up", ours, "down", "failed", "2026-12-17")
        site("dead", "timeout connecting", "down")
        site("blocked", ours, "quarantined", "failed")
        c.execute(sql)
        rows = c.execute("SELECT s.host, s.status, s.fail_streak, s.ready_at <= now(), u.state, u.attempts"
                         " FROM sites s JOIN urls u ON u.site_id = s.id ORDER BY s.id").fetchall()
    assert rows == [("never", "new", 0, True, "pending", 0), ("was_up", "up", 0, True, "pending", 0),
                    ("dead", "down", 9, False, "pending", 4), ("blocked", "quarantined", 9, False, "failed", 4)]


def test_health_notices_that_nothing_answers(settings):
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        c.execute("INSERT INTO sites (host) VALUES ('x')")
        c.execute("INSERT INTO urls (site_id, url) SELECT id, 'x' FROM sites")
        c.execute("INSERT INTO fetches (url_id, status) SELECT u.id, CASE WHEN n <= 20 THEN 200 END"
                  " FROM urls u, generate_series(1, 300) n")
        assert "almost no site answers" in maintain.problems(c, settings)[0]
        c.execute("UPDATE fetches SET status = 200 WHERE id % 2 = 0")
        assert maintain.problems(c, settings) == []


def test_sites_blocked_after_working_get_a_second_look(settings):
    sql = (files("torparse.migrations") / "0008_requarantine.sql").read_text()
    with psycopg.connect(settings.database_url, autocommit=True) as c:
        for name, last_up in (("worked", "2026-12-17"), ("first_page", None)):
            s = c.execute("INSERT INTO sites (host, status, last_up) VALUES (%s, 'quarantined', %s) RETURNING id",
                          (name, last_up)).fetchone()[0]
            c.execute("INSERT INTO urls (site_id, url, state, attempts, last_error) VALUES"
                      " (%s, %s, 'done', 1, NULL), (%s, %s, 'failed', 1, 'quarantined')",
                      (s, f"{name}/a", s, f"{name}/b"))
        c.execute(sql)
        rows = c.execute("SELECT s.host, s.status, s.ready_at <= now(), u.url, u.state FROM sites s"
                         " JOIN urls u ON u.site_id = s.id ORDER BY 1, 4").fetchall()
    assert rows == [("first_page", "quarantined", None, "first_page/a", "done"),
                    ("first_page", "quarantined", None, "first_page/b", "failed"),
                    ("worked", "up", True, "worked/a", "done"), ("worked", "up", True, "worked/b", "pending")]
