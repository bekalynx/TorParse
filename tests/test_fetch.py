import asyncio
import errno
import gc
import gzip
import os
import zlib

import pytest

from fakeweb import FakeTor, http
from torparse.fetch import fetch
from torparse.guard import abuse_reason, decode, is_abusive, strip_embedded_media

A, B = "a" * 56 + ".onion", "b" * 56 + ".onion"


def get(answer, path="/", **kw):
    """Fetch from a one-site fake web; answer is bytes, a {path: bytes} dict or a function."""
    async def site(p, w):
        if callable(answer):
            return await answer(p, w)
        return answer[p] if isinstance(answer, dict) else answer

    async def go():
        async with FakeTor() as tor:
            tor.sites[A] = site
            return await fetch(f"http://{A}{path}", tor.proxy, **kw), tor
    return asyncio.run(go())


def test_plain_page():
    r, tor = get(http("<p>hi", Server="nginx"))
    assert (r.status, r.body, r.error, r.skipped) == (200, b"<p>hi", None, None)
    assert r.headers["server"] == "nginx"
    method, *_, head = tor.requests[0]
    assert method == "GET" and "Firefox" in head and "python" not in head.lower()


def test_proxy_environment_is_ignored(monkeypatch):
    for k in ("ALL_PROXY", "HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(k, "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "*")
    r, tor = get(http("ok"))
    assert r.body == b"ok" and tor.hosts[A] == 1


@pytest.mark.parametrize("enc,data", [
    ("gzip", gzip.compress(b"hello")), ("deflate", zlib.compress(b"hello")),
    ("deflate", zlib.compress(b"hello", wbits=-15)), ("identity", b"hello"),
])
def test_compression(enc, data):
    assert get(http(data, Content_Encoding=enc))[0].body == b"hello"


@pytest.mark.parametrize("resp,why", [
    (http(b"\xff\xd8\xff", ctype="image/jpeg"), "content type image/jpeg"),
    (http(b"\xff\xd8\xff\xe0" + b"x" * 5000, ctype="text/html"), "binary"),
    (http(b"\x89PNG", ctype=None), "binary"),
    (http(b"\0\0\0\x20ftypmp42", ctype="text/plain"), "binary"),
    (http(gzip.compress(b"GIF89a"), Content_Encoding="gzip"), "binary"),
    (http(b"x", Content_Encoding="br"), "encoding br"),
])
def test_media_is_never_kept(resp, why):
    r, _ = get(resp)
    assert why in r.skipped and r.body is None


def test_size_caps():
    r, _ = get(http("x" * 10_000), max_bytes=1000)
    assert r.truncated and len(r.body) == 1000
    import tracemalloc
    tracemalloc.start()
    bomb = gzip.compress(b"x" * 300_000_000, 1)
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    r, _ = get(http(bomb, Content_Encoding="gzip"), max_bytes=1_000_000)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    assert r.truncated and len(r.body) == 1_000_000 and peak < 30_000_000


def test_redirects():
    r, _ = get({"/": http(status="302 Found", Location="/in"), "/in": http("in")})
    assert r.final_url.endswith("/in") and r.body == b"in"
    r, tor = get(http(status="301 Moved", Location=f"http://{B}/x"))
    assert r.redirect_to == f"http://{B}/x" and tor.hosts[B] == 0
    r, tor = get(http(status="302 Found", Location="https://example.com/"))
    assert r.redirect_to is None and r.skipped and set(tor.hosts) == {A}
    r, tor = get(http(status="302 Found", Location="/"))
    assert r.skipped == "too many redirects" and len(tor.requests) == 6


def test_malformed_redirect_is_an_answer():
    # httpx fails on these by itself, which made sites that answer look unreachable
    r, _ = get({"/": http(status="302 Found", Location="http:login"), "/login": http("in")})
    assert r.connected and r.error is None and r.body == b"in"
    r, _ = get(http(status="302 Found", Location="http://[bad"))
    assert r.connected and r.error is None and r.skipped and r.headers["location"] == "http://[bad"


def test_cookie_wall_on_redirect():
    async def site(path, w):
        head = tor_requests[-1][3]
        if "cookie: seen=1" in head.lower():
            return http("welcome")
        return http(status="302 Found", Location="/", Set_Cookie="seen=1")

    async def go():
        async with FakeTor() as tor:
            nonlocal tor_requests
            tor_requests, tor.sites[A] = tor.requests, site
            first = await fetch(f"http://{A}/", tor.proxy)
            await fetch(f"http://{A}/", tor.proxy)
            return first, "cookie" in tor.requests[2][3].lower()
    tor_requests = []
    first, leaked = asyncio.run(go())
    assert first.body == b"welcome" and not leaked


def test_slow_servers():
    async def silent(p, w):
        await asyncio.sleep(5)

    async def drip(p, w):
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n")
        for _ in range(100):
            w.write(b"x")
            await w.drain()
            await asyncio.sleep(0.05)
    r, _ = get(silent, first_byte_s=0.3)
    assert r.error == "timeout connecting" and not r.connected and r.elapsed_ms < 2000
    r, _ = get(drip, first_byte_s=0.3, total_s=0.8)
    assert r.error == "timeout reading page" and r.connected and r.body is None and 600 < r.elapsed_ms < 2000


@pytest.mark.parametrize("raw", [
    b"", b"garbage\r\n\r\n", b"HTTP/1.1 999 What\r\n\r\n", b"HTTP/1.1 200 OK\r\nBad Header\r\n\r\n",
    b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\nshort",
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
    b"HTTP/1.1 200 OK\r\nX: " + b"a" * 500_000, b"HTTP/1.1 302 Found\r\nLocation: http://[bad\r\n\r\n",
    b"HTTP/1.1 302 Found\r\nLocation: \xff\xfe\r\nContent-Length: 0\r\n\r\n",
    http(b"notgzip", Content_Encoding="gzip"),
])
def test_broken_servers_never_raise(raw):
    r, _ = get(raw or (lambda p, w: asyncio.sleep(0)), first_byte_s=3)
    assert r.error or r.skipped or r.status


def test_unreachable_and_clearnet():
    async def go():
        async with FakeTor() as tor:
            return await fetch(f"http://{A}/", tor.proxy), await fetch("http://example.com/", tor.proxy), tor
    dead, clear, tor = asyncio.run(go())
    assert dead.error and not dead.connected
    assert clear.skipped == "not an onion address" and "example.com" not in tor.hosts


def test_failed_connections_are_closed():
    def open_files():
        return len(os.listdir("/proc/self/fd"))

    async def go():
        async def silent(r, w):
            await r.read()
            w.close()
        mute = await asyncio.start_server(silent, "127.0.0.1", 0)
        async with FakeTor() as tor:
            gc.collect()
            gc.disable()  # the garbage collector would hide the leak
            before = open_files()
            for proxy in (tor.proxy, f"socks5h://127.0.0.1:{mute.sockets[0].getsockname()[1]}"):
                got = await asyncio.gather(*(fetch(f"http://{A}/", proxy, first_byte_s=0.3) for _ in range(10)))
                assert all(r.error and not r.our_fault for r in got)
            await asyncio.sleep(0.1)
            return before, open_files()
    try:
        before, after = asyncio.run(go())
    finally:
        gc.enable()
    assert after <= before + 1


def test_running_out_of_files_is_our_fault(monkeypatch):
    async def no_files(*_, **__):
        raise OSError(errno.EMFILE, "Too many open files")

    async def go():
        monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", no_files)
        monkeypatch.setattr(asyncio.get_running_loop(), "sock_connect", no_files)
        return await fetch(f"http://{A}/", "socks5h://127.0.0.1:9")
    r = asyncio.run(go())
    assert r.our_fault and not r.connected, r.error


def test_malformed_proxy_reply_is_an_error_not_a_crash():
    async def go():
        async def bad(r, w):
            await r.read(3)
            w.write(b"\x05\x00")
            await r.read(100)
            w.write(b"\x05\xf4\x00")
            w.close()
        srv = await asyncio.start_server(bad, "127.0.0.1", 0)
        return await fetch(f"http://{A}/", f"socks5h://127.0.0.1:{srv.sockets[0].getsockname()[1]}")
    r = asyncio.run(go())
    assert r.error and not r.connected


def test_embedded_media_is_stripped():
    html = b'<img src="data:image/png;base64,iVBORw0KGgo=" alt="x"><p>data:text;base64, later words</p>'
    assert strip_embedded_media(html) == (
        b'<img src="data:image/png;base64," alt="x"><p>data:text;base64, later words</p>')
    wrapped = b"data:image/png;base64," + b"\n".join([b"A" * 76] * 3) + b'" end'
    assert strip_embedded_media(wrapped) == b'data:image/png;base64," end'


def test_abuse_filter_needs_more_than_a_mention():
    assert is_abusive("<title>Child porn</title>")
    assert is_abusive("<title>Детское порно</title>")
    assert is_abusive("<p>child porn " * 5)
    assert not is_abusive("<title>Market</title>Rules: no child porn, no weapons")
    assert not is_abusive("<title>Stop child porn: report it</title>")
    assert abuse_reason("<title>Child porn</title>") == "title" and abuse_reason("<p>child porn " * 5) == "mentions"
    # rules and news on big forums mention it many times, always against it
    rules = "<title>Forum</title>" + "<li>Child porn is forbidden. Детское порно запрещено.</li>" * 5
    news = "<title>News</title>" + "<p>Police arrested a man for child porn. More text here to be safe.</p>" * 5
    assert abuse_reason(rules) is None and abuse_reason(news) is None
    assert abuse_reason("<title>No limits</title>" + "<p>no limits child porn</p>" * 5) == "mentions"


def test_decode():
    assert decode("каз".encode("cp1251"), "text/html; charset=windows-1251") == "каз"
    assert decode('<meta charset="cp1251">каз'.encode("cp1251")).endswith("каз")
    assert decode(b"x", "text/html; charset=nonsense") == "x"
