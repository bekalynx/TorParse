import asyncio
import threading

import psycopg
import pytest
from psycopg import AsyncConnection

from test_frontier import host
from torparse import frontier, parser_worker
from torparse.blobs import BlobStore

TABLES = {
    "pages": "SELECT u.url, p.blob_sha, p.title, p.lang, p.text_len, p.text_simhash, p.layout_simhash, p.flags,"
             " p.first_seen, p.last_seen, p.status FROM pages p JOIN urls u ON u.id = url_id ORDER BY 1, 2",
    "links": "SELECT u.url, l.url, l.host FROM page_links l JOIN pages p ON p.id = page_id JOIN urls u ON u.id = url_id"
             " ORDER BY 1, 2",
    "entities": "SELECT u.url, p.blob_sha, e.kind, e.value FROM page_entities pe JOIN pages p ON p.id = page_id"
                " JOIN urls u ON u.id = url_id JOIN entities e ON e.id = entity_id ORDER BY 1, 2, 3, 4",
}


def add_pages(db, store, pages):
    """pages: {url: [body, body, ...]}, each body one visit in order."""
    async def go():
        async with await AsyncConnection.connect(db, autocommit=True) as conn:
            await frontier.enqueue(conn, pages)
            for url, bodies in pages.items():
                uid = (await (await conn.execute("SELECT id FROM urls WHERE url = %s", (url,))).fetchone())[0]
                for b in bodies:
                    await frontier.record_fetch(conn, uid, blob=store.put(b), status=200, final_url=url,
                                                content_type="text/html")
    asyncio.run(go())


def dump(db):
    with psycopg.connect(db) as c:
        return {k: c.execute(q).fetchall() for k, q in TABLES.items()}


def html(i, extra=""):
    return (f"<title>Shop {i}</title><p>number {i} telegram: @shop_{i % 7} boss{i % 5}@mail.kz"
            f"<a href='http://{host(1000 + i % 9)}/'>x</a>{extra}").encode()


@pytest.mark.heavy
def test_parallel_processes_and_reparse_reproduces_everything(fresh_db, tmp_path):
    store = BlobStore(tmp_path)
    add_pages(fresh_db, store, {f"http://{host(i)}/": [html(i), html(i), html(i, "new version")] for i in range(150)})
    parser_worker.run(fresh_db, str(tmp_path), workers=6, until_empty=True)
    first = dump(fresh_db)
    assert len(first["pages"]) == 300                      # two versions each; the repeat visit is not a new one
    assert len(first["links"]) == 300 and len(first["entities"]) == 600
    with psycopg.connect(fresh_db, autocommit=True) as c:
        assert c.execute("SELECT count(*) FROM parse_queue").fetchone() == (0,)
        assert parser_worker.requeue(c) == 0               # nothing outdated
        assert parser_worker.requeue(c, everything=True) == 300
    parser_worker.run(fresh_db, str(tmp_path), workers=6, until_empty=True)
    assert dump(fresh_db) == first


def test_repeat_visit_extends_last_seen(fresh_db, tmp_path):
    store, u = BlobStore(tmp_path), f"http://{host(1)}/"
    with psycopg.connect(fresh_db, autocommit=True) as c:
        add_pages(fresh_db, store, {u: [html(1)]})
        assert parser_worker.step(c, store)
        add_pages(fresh_db, store, {u: [html(1)]})
        assert parser_worker.step(c, store) and not parser_worker.step(c, store)
        assert c.execute("SELECT count(*), bool_and(last_seen > first_seen) FROM pages").fetchone() == (1, True)


def test_stale_parser_cannot_overwrite(fresh_db, tmp_path):
    store = BlobStore(tmp_path)
    add_pages(fresh_db, store, {f"http://{host(1)}/": [html(1)]})
    with psycopg.connect(fresh_db, autocommit=True) as c:
        old = parser_worker.claim(c, lease_s=0)
        new = parser_worker.claim(c)
        page = parser_worker.parse(html(1), "http://x/")
        assert not parser_worker.save(c, old[0], old[1], old[4], page)
        assert parser_worker.save(c, new[0], new[1], new[4], page)


def test_unparseable_page_is_given_up_and_reported(fresh_db, tmp_path, monkeypatch):
    store = BlobStore(tmp_path)
    add_pages(fresh_db, store, {f"http://{host(1)}/": [html(1)], f"http://{host(2)}/": [html(2)]})
    real = parser_worker.parse

    def flaky(body, *a):
        if b"Shop 1" in body:
            raise ValueError("boom\x00")
        return real(body, *a)
    monkeypatch.setattr(parser_worker, "parse", flaky)
    with psycopg.connect(fresh_db, autocommit=True) as c:
        while parser_worker.step(c, store):
            c.execute("UPDATE parse_queue SET ready_at = '-infinity'")
        attempts, error = c.execute("SELECT attempts, error FROM parse_queue").fetchone()
        assert attempts == 3 and "boom" in error
        assert c.execute("SELECT title FROM pages").fetchall() == [("Shop 2",)]


@pytest.mark.heavy
def test_killed_worker_is_replaced(fresh_db, tmp_path):
    """One process dies mid-run (kill -9): run() replaces it and finishes."""
    import multiprocessing as mp
    import time
    store = BlobStore(tmp_path)
    add_pages(fresh_db, store, {f"http://{host(i)}/": [html(i, "<p>word</p>" * 3000)] for i in range(60)})
    killed = []

    def killer():
        while not mp.active_children():
            time.sleep(0.05)
        with psycopg.connect(fresh_db, autocommit=True) as c:
            while not c.execute("SELECT 1 FROM pages").fetchone():
                time.sleep(0.01)
            mp.active_children()[0].kill()
            killed.append(True)
            time.sleep(0.5)
            c.execute("UPDATE parse_queue SET ready_at = '-infinity'")   # instead of waiting for the lease
    t = threading.Thread(target=killer)
    t.start()
    parser_worker.run(fresh_db, str(tmp_path), workers=2, until_empty=True)
    t.join()
    parser_worker.run(fresh_db, str(tmp_path), workers=1, until_empty=True)
    assert killed and len(dump(fresh_db)["pages"]) == 60


def test_workers_exit_when_the_parent_is_killed(fresh_db, tmp_path):
    import os
    import subprocess
    import sys
    import time
    code = f"from torparse.parser_worker import run\nif __name__ == '__main__': run({fresh_db!r}, {str(tmp_path)!r}, 2)"
    script = tmp_path / "run.py"
    script.write_text(code)
    p = subprocess.Popen([sys.executable, str(script)])
    kids = f"/proc/{p.pid}/task/{p.pid}/children"
    pids = []
    while len(pids) < 3:                                # two workers and multiprocessing's tracker
        time.sleep(0.1)
        with open(kids) as f:
            pids = f.read().split()
    time.sleep(2)
    p.kill()
    p.wait()
    deadline = time.monotonic() + 10
    while any(os.path.exists(f"/proc/{k}") for k in pids):
        assert time.monotonic() < deadline, "orphaned workers"
        time.sleep(0.1)
