import asyncio

import psycopg
import pytest
from psycopg import AsyncConnection
from typer.testing import CliRunner

from test_frontier import host
from test_parser_worker import add_pages, html
from torparse import parser_worker, pins
from torparse.blobs import BlobStore
from torparse.cli import app
from torparse.frontier import claim, enqueue


@pytest.fixture
def conn(fresh_db):
    with psycopg.connect(fresh_db, autocommit=True) as c:
        yield c


def site(c, n, pages, strong, status="up"):
    """A site with stored pages, the first `strong` of them about the target."""
    s = c.execute("INSERT INTO sites (host, status, relevance, off_focus) VALUES (%s, %s, 2, true) RETURNING id",
                  (host(n), status)).fetchone()[0]
    c.execute("INSERT INTO blobs (sha256, size_raw, size_stored) VALUES ('x', 1, 1) ON CONFLICT DO NOTHING")
    c.execute("WITH u AS (INSERT INTO urls (site_id, url, state) SELECT %s, %s || i, 'done'"
              " FROM generate_series(1, %s) i RETURNING id)"
              " INSERT INTO pages (url_id, blob_sha, base_url, first_seen, last_seen, parser_version, text_len,"
              " links_internal, flags, relevance) SELECT id, 'x', 'x', now(), now(), 1, 1, 0, '{}',"
              " CASE WHEN row_number() OVER (ORDER BY id) <= %s THEN 2 ELSE 0 END FROM u",
              (s, f"http://{host(n)}/", pages, strong))
    return s


def tiers(c):
    return dict(c.execute("SELECT id, tier FROM sites").fetchall())


def relevant(c, s, n):
    c.execute("UPDATE pages SET relevance = CASE WHEN url_id IN (SELECT id FROM urls WHERE site_id = %s"
              " ORDER BY id LIMIT %s) THEN 2 ELSE 0 END WHERE url_id IN (SELECT id FROM urls WHERE site_id = %s)", (s, n, s))


def test_rule_pins_big_target_sites_and_releases_them_late(conn, monkeypatch):
    monkeypatch.setattr(pins, "MIN_TARGET_PAGES", 10)
    forum, small, thin, blocked = site(conn, 1, 100, 12), site(conn, 2, 9, 9), site(conn, 3, 300, 20), \
        site(conn, 4, 50, 50, "quarantined")
    pins.apply_rule(conn)
    assert tiers(conn) == {forum: 4, small: 2, thin: 2, blocked: 2}
    assert conn.execute("SELECT count(*) FROM parse_queue").fetchone() == (100,)   # to follow the skipped links
    conn.execute("DELETE FROM parse_queue")
    relevant(conn, forum, 6)
    pins.apply_rule(conn)
    assert tiers(conn)[forum] == 4                      # below 10%, but not yet below 5%
    assert conn.execute("SELECT count(*) FROM parse_queue").fetchone() == (0,)
    relevant(conn, forum, 4)
    pins.apply_rule(conn)
    assert tiers(conn)[forum] == 2


def test_rule_has_a_maximum_and_respects_people(conn, monkeypatch):
    monkeypatch.setattr(pins, "MIN_TARGET_PAGES", 10)
    monkeypatch.setattr(pins, "MAX_AUTO", 2)
    a, b, c, d, e = (site(conn, i, 40, n) for i, n in enumerate((20, 25, 30, 40, 0)))
    pins.set_pin(conn, d, "off")
    pins.set_pin(conn, e, "on")
    for _ in range(2):
        pins.apply_rule(conn)
        assert tiers(conn) == {a: 2, b: 4, c: 4, d: 2, e: 4}


def test_pinned_site_grows_again(conn, fresh_db, tmp_path):
    store, home = BlobStore(tmp_path), f"http://{host(1)}/"
    page = html(1, "".join(f"<a href='/t{chr(97 + i)}'>x</a>" for i in range(20)))
    conn.execute("UPDATE tiers SET max_urls = 5 WHERE tier < 4")
    add_pages(fresh_db, store, {home: [page]})

    def parse_all():
        while parser_worker.step(conn, store):
            pass
        return conn.execute("SELECT url_count FROM sites WHERE host = %s", (host(1),)).fetchone()[0]
    assert parse_all() == 5
    pins.set_pin(conn, conn.execute("SELECT id FROM sites WHERE host = %s", (host(1),)).fetchone()[0], "on")
    assert parse_all() == 21


def test_pinned_sites_are_claimed_first(fresh_db):
    async def go():
        async with await AsyncConnection.connect(fresh_db, autocommit=True) as c:
            await enqueue(c, [f"http://{host(i)}/" for i in range(200)])
            await c.execute("UPDATE sites SET relevance = 2, pin = CASE WHEN id % 2 = 0 THEN 'auto' END")
            got = [(await claim(c)).site_id % 2 == 0 for _ in range(100)]
            assert 65 <= sum(got) <= 93
    asyncio.run(go())


def test_commands(conn, fresh_db, monkeypatch):
    monkeypatch.setenv("TORPARSE_DATABASE_URL", fresh_db)
    s = site(conn, 1, 20, 5)
    blocked = site(conn, 2, 1, 1, "quarantined")

    def run(*args):
        r = CliRunner().invoke(app, ["pin", *args])
        return r.exit_code, r.output
    code, out = run("on", str(s))
    assert code == 0 and "20 stored pages" in out and tiers(conn)[s] == 4
    assert "5 of 20" in run("list")[1]
    assert run("off", host(1))[0] == 0 and tiers(conn)[s] == 2
    assert run("auto", str(s))[0] == 0 and conn.execute("SELECT pin FROM sites WHERE id = %s", (s,)).fetchone() == (None,)
    assert run("on", "999999")[0] == 1 and run("on", str(blocked))[0] == 1
