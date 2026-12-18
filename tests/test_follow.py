import asyncio
import random
from dataclasses import replace

import psycopg
import pytest
from psycopg import AsyncConnection

from fakeweb import FakeTor, http
from test_frontier import host
from torparse import discover, parser_worker
from torparse.blobs import BlobStore
from torparse.crawler import Crawler, Limits
from torparse.discover import parse_directory, parse_results, queries
from torparse.frontier import claim, enqueue, revisit_due
from torparse.parse import parse
from torparse.settings import load
from torparse.targets import MENTION, NONE, STRONG, Matcher, expand
from torparse.torpool import TorPool
from torparse.urls import template, worth_following

H = f"http://{host(1)}"
KZ = Matcher(expand(["Kazakhstan"]))


@pytest.mark.parametrize("path,want", [
    ("/product/123/x", "/product/{n}/x"), ("/cal/2026/12/17", "/cal/{n}/{n}/{n}"),
    ("/s?q=a&p=2", "/s?"), ("/f/9f86d081884c7d65", "/f/{h}"), ("/facade", "/facade"), ("/cal/123456789", "/cal/{n}"),
    ("/t/550e8400-e29b-41d4-a716-446655440000", "/t/{h}"),
])
def test_template(path, want):
    assert template(H + path) == want


@pytest.mark.parametrize("path", ["/logout", "/cart/", "/?add-to-cart=5", "/shop?orderby=price", "/p?replytocom=3",
                                  "/login.php", "/a.jpg", "/x?a=1&filter_color=red", "/?add_to_wishlist=1"])
def test_pointless_links(path):
    assert not worth_following(H + path)


@pytest.mark.parametrize("path", ["/cartridges", "/product/login-methods", "/?page=2", "/shop?product_id=4", "/order/1"])
def test_useful_links(path):
    assert worth_following(H + path)


@pytest.mark.parametrize("body,want", [
    ("<title>Доставка по Казахстану</title>", STRONG),
    ("<p>Алматы, Астана, Шымкент", STRONG),
    ("<p>We ship to Kazakhstan", MENTION),
    ("<p>Құжаттар мен басқа да тауарлар бар, бізге қазір жазыңыз", STRONG),       # Kazakh language
    ("<p>call +7 701 123 45 67", STRONG),
    ("<p>mail boss@shop.kz", MENTION),
    ("<p>call +7 916 123 45 67", NONE),                                          # Russian number
    ("<select><option>Japan<option>Kazakhstan<option>Kenya</select>", NONE),    # country drop-down
    ("<p>Семей и друзей, снастанами", NONE),
])
def test_relevance(body, want):
    assert KZ.page(parse(body.encode(), H + "/", "text/html; charset=utf-8"), H + "/")[0] == want


def test_targets():
    assert KZ.link(H + "/product/kazakhstan-driving-license") and KZ.link(H + "/c/12", "Паспорт Казахстана")
    assert KZ.link(H + "/city/nur-sultan") and KZ.link(H + "/?q=%D0%9A%D0%B0%D0%B7%D0%B0%D1%85%D1%81%D1%82%D0%B0%D0%BD")
    assert not KZ.link(H + "/product/1", "Passport")
    other = Matcher(expand(["Uzbekistan", "phone:uz"]))
    assert other.link(H + "/uzbekistan/") and not other.link(H + "/kazakhstan/") and other.phones == {"UZ"}
    assert Matcher([]).page(parse(b"x", H), H) == (None, [])
    assert expand(["", " ", "*"]) == [] and all(w.strip("*") for w in expand(["kazakhstan"]))
    assert "kazakhstan" not in queries(["казах*", "lang:kk"]) and queries(["tenge", "казах*"]) == ["tenge"]


def test_ahmia_results():
    page = (f"<ol><li><h4><a href='/search/redirect?search_term=x&redirect_url={H}/shop'>a</a></h4></li>"
            f"<li><h4><a href='https://example.com'>b</a></h4></li></ol>")
    assert parse_results(page) == [H + "/shop"]


def grow(db, tmp_path, sites, seeds, targets=("kazakhstan",)):
    """Crawl and parse a fake web until nothing is left; returns (query, FakeTor)."""
    store = BlobStore(tmp_path)
    with psycopg.connect(db, autocommit=True) as c:
        c.cursor().executemany("INSERT INTO targets (word) VALUES (%s)", [(w,) for w in expand(targets)])

    def parse_all():
        with psycopg.connect(db, autocommit=True) as c:
            n = 0
            while parser_worker.step(c, store):
                n += 1
            return n

    async def go():
        async with FakeTor() as tor:
            for h, fn in sites.items():
                async def site(p, w, fn=fn):
                    out = fn(p)
                    return http(out) if out is not None else http("gone", "404 Not Found")
                tor.sites[h] = site
            async with await AsyncConnection.connect(db, autocommit=True) as conn:
                await enqueue(conn, seeds)
            while True:
                pool = TorPool([tor.proxy], probes=(seeds[0],), probe_timeout_s=1)
                await Crawler(db, pool, store, Limits(min_delay_s=0, retry_s=0.01, max_down_s=0.02)).run(until_empty=True)
                if not await asyncio.to_thread(parse_all):
                    return tor
    tor = asyncio.run(asyncio.wait_for(go(), 120))

    def q(sql):
        with psycopg.connect(db) as c:
            return c.execute(sql).fetchall()
    return q, tor


def count(tor, h):
    return sum(1 for r in tor.requests if r[1] == h)


def test_the_crawl_grows_towards_the_target(fresh_db, tmp_path):
    directory, kz, trap, hidden = (host(i) for i in range(4))
    filler = "<p>" + " ".join(f"word{i}" for i in range(50))

    def s_directory(p):
        return f"<a href='http://{kz}/'>1</a> <a href='http://{trap}/'>2</a> mirror: text {filler}" if p == "/" else None

    def s_kz(p):                                        # 12 levels deep, all about Kazakhstan
        n = int(p.strip("/") or 0)
        return f"<title>Магазин Казахстан {n}</title><a href='/{n + 1}'>next</a><a href='/logout'>x</a>{filler}"

    def s_trap(p):                                      # endless calendar and filters, unrelated to the target
        return "".join(f"<a href='/cal/{random.randrange(10**6)}'>d</a><a href='/l?f{i}={i}'>f</a>" for i in range(40))

    def s_hidden(p):                                    # looks unrelated; one link says otherwise
        if p == "/":
            return f"{filler}<a href='/a'>Shoes</a><a href='/z'>Доставка в Казахстан</a>"
        if p == "/z":
            return "<h1>Казахстан: Алматы, Астана</h1><a href='/z/deep'>more</a>"
        if p == "/a":
            return "shoes <a href='/a/b'>b</a>"
        if p == "/a/b":
            return "<a href='/a/b/c'>c</a>"
        return "end"
    q, tor = grow(fresh_db, tmp_path, {directory: s_directory, kz: s_kz, trap: s_trap, hidden: s_hidden},
                  [f"http://{directory}/", f"http://{hidden}/"])
    rel = dict(q("SELECT host, relevance FROM sites"))
    assert rel == {directory: 0, kz: 2, trap: 0, hidden: 2}
    assert count(tor, kz) == 9                          # depth 0..8; never /logout
    assert count(tor, trap) <= 30                       # the endless site got only a shallow look
    paths = {r[2] for r in tor.requests if r[1] == hidden}
    assert {"/", "/a", "/z", "/z/deep", "/a/b", "/a/b/c"} <= paths   # turned out relevant: crawled deeper


def test_trap_on_a_relevant_site_is_capped(fresh_db, tmp_path):
    h = host(1)

    def site(p):
        return ("<title>Kazakhstan shop</title><a href='/real/page'>r</a>"
                + "".join(f"<a href='/cal/{random.randrange(10**9)}'>d</a>" for _ in range(30)))
    with psycopg.connect(fresh_db, autocommit=True) as c:
        c.execute("UPDATE tiers SET max_per_template = 25 WHERE tier = 3")
    q, tor = grow(fresh_db, tmp_path, {h: site}, [f"http://{h}/"])
    assert count(tor, h) == 27                          # home, /real/page and 25 calendar pages
    assert q("SELECT template, n FROM url_templates ORDER BY 1") == [("/", 1), ("/cal/{n}", 25), ("/real/page", 1)]
    assert q("SELECT url_count FROM sites") == [(27,)]


def test_spam_farm_loses_focus_but_real_site_keeps_it(fresh_db, tmp_path):
    farm, shop = host(1), host(2)

    def s_farm(p):
        n = int(p.strip("/") or 0)
        words = "Алматы Казахстан Астана" if n % 20 == 0 else "bitcoin wiki"
        return f"<p>{n} {words}" + "".join(f"<a href='/{n * 4 + i}'>x</a>" for i in range(1, 5))

    def s_shop(p):
        return s_farm("/0").replace("<p>0", f"<p>{p}") if p == "/" else f"<p>{p} Алматы Казахстан Астана"
    with psycopg.connect(fresh_db, autocommit=True) as c:
        c.execute("UPDATE tiers SET max_urls = 100")
    q, _ = grow(fresh_db, tmp_path, {farm: s_farm, shop: s_shop}, [f"http://{farm}/", f"http://{shop}/"])
    assert dict(q("SELECT host, tier FROM sites")) == {farm: 2, shop: 3}


def test_clones_are_found_and_crawled_shallowly(fresh_db, tmp_path):
    rnd = random.Random(1)
    words = [f"word{rnd.randrange(3000)}" for _ in range(600)]

    def shop(p, title="Kazakhstan market"):
        links = "".join(f"<li class=p{i % 5}><a href='{p.rstrip('/')}/{i}'>item</a></li>" for i in range(3))
        return f"<title>{title}</title><ul>{links}</ul><p>{' '.join(words)}</p>"

    def other(p):
        return f"<title>Kazakhstan</title><ul><li class=p0><a>x</a></ul><p>{' '.join(reversed(words[:400]))} other"
    a, b, c = host(1), host(2), host(3)
    with psycopg.connect(fresh_db, autocommit=True) as conn:
        conn.execute("UPDATE tiers SET max_depth = 3 WHERE tier = 3")
    q, tor = grow(fresh_db, tmp_path, {a: shop, b: lambda p: shop(p, "Kazakhstan market 2"), c: other},
                  [f"http://{h}/" for h in (a, b, c)])
    ids = dict(q("SELECT host, id FROM sites"))
    clones = dict(q("SELECT host, clone_of FROM sites"))
    original = min((a, b), key=ids.get)
    copy = b if original == a else a
    assert clones == {original: None, copy: ids[original], c: None}
    assert count(tor, copy) < count(tor, original) == 1 + 3 + 9 + 27


def test_revisits(fresh_db, tmp_path):
    h = host(1)
    q, _ = grow(fresh_db, tmp_path, {h: lambda p: "<title>Kazakhstan</title><a href='/a'>a</a>"}, [f"http://{h}/"])

    async def due():
        async with await AsyncConnection.connect(fresh_db, autocommit=True) as conn:
            return await revisit_due(conn)
    assert asyncio.run(due()) == 0
    with psycopg.connect(fresh_db, autocommit=True) as c:
        c.execute("UPDATE urls SET done_at = now() - interval '2 days'")
    assert asyncio.run(due()) == 1                      # the home page daily, deeper pages less often
    assert q("SELECT u.depth FROM urls u WHERE state = 'pending'") == [(0,)]
    assert q("SELECT count(*) FROM sites WHERE ready_at IS NOT NULL") == [(1,)]


def test_relevant_sites_go_first(fresh_db):
    async def go():
        async with await AsyncConnection.connect(fresh_db, autocommit=True) as conn:
            await enqueue(conn, [f"http://{host(i)}/" for i in range(200)])
            await conn.execute("UPDATE sites SET relevance = CASE WHEN id % 2 = 0 THEN 2 ELSE 0 END")
            got = [(await claim(conn)).site_id % 2 == 0 for _ in range(100)]
            assert 65 <= sum(got) <= 93                 # about 4 in 5, and the others are not starved
    asyncio.run(go())


@pytest.mark.heavy
def test_parallel_enqueue_respects_limits_without_deadlock(fresh_db):
    async def worker(n):
        rnd = random.Random(n)
        async with await AsyncConnection.connect(fresh_db, autocommit=True) as c:
            for _ in range(40):
                await enqueue(c, [f"http://{host(rnd.randrange(30))}/{rnd.randrange(10**6)}" for _ in range(20)])

    async def go():
        async with await AsyncConnection.connect(fresh_db, autocommit=True) as c:
            await c.execute("UPDATE tiers SET max_per_template = 50")
        await asyncio.gather(*(worker(n) for n in range(20)))
    asyncio.run(go())
    with psycopg.connect(fresh_db) as c:
        assert c.execute("SELECT DISTINCT url_count FROM sites").fetchall() == [(50,)]
        assert c.execute("SELECT count(*) FROM urls").fetchone() == (30 * 50,)


def test_directories_and_searches():
    a, b = host(1), host(2)
    assert parse_directory(f'<a href="http://www.{a}/x">x</a> | {b.upper()} | {{"fqdn":"{a}"}} x{b} short.onion') == \
        [f"http://{a}/", f"http://{b}/"]
    q = queries(expand(["kazakhstan"]))
    assert "казахстан паспорт" in q and "nur-sultan" not in q and len(q) == len(set(q))
    assert "казахстан паспорт" not in queries(["uzbekistan"])


def test_seeding_fails_loudly_only_when_nothing_answers(fresh_db, monkeypatch):
    s = replace(load(), database_url=fresh_db)
    monkeypatch.setattr(discover, "search", lambda q, p: None)
    monkeypatch.setattr(discover, "read_directory", lambda n, p: None)
    with pytest.raises(RuntimeError, match="could be reached"):
        asyncio.run(discover.seed(s))
    many = [f"http://{host(i)}/" for i in range(1200)]
    monkeypatch.setattr(discover, "read_directory", lambda n, p: many if n == "daunt" else None)
    assert asyncio.run(discover.seed(s)) == 1200
    assert asyncio.run(discover.seed(s)) == 0
