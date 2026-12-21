"""Fetch one page through Tor.

GET only, text only, never outside the onion service that was leased. Every
limit is enforced while streaming, so a hostile server cannot exhaust memory.
"""
from __future__ import annotations

import asyncio
import errno
import ssl
import time
import zlib
from dataclasses import dataclass, field

import httpcore
import httpx
from httpcore._backends.auto import AutoBackend

from .guard import TEXT_TYPES, looks_binary
from .urls import normalize, onion_of

HEADERS = {  # what Tor Browser sends
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}
REDIRECTS = {301, 302, 303, 307, 308}


def _tls() -> ssl.SSLContext:
    # The onion address already authenticates the server; certificates there are
    # usually self-signed.
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


_TLS = _tls()


class _Backend(AutoBackend):
    """Remembers its connections so that they can be closed for certain.

    httpcore forgets a connection when the SOCKS proxy cannot reach the site or the
    attempt times out. With many dead sites the process ran out of open files.
    """

    def __init__(self) -> None:
        super().__init__()
        self._streams: list[httpcore.AsyncNetworkStream] = []

    async def connect_tcp(self, *args, **kwargs) -> httpcore.AsyncNetworkStream:
        stream = await super().connect_tcp(*args, **kwargs)
        self._streams.append(stream)
        return stream

    async def close_all(self) -> None:
        for stream in self._streams:
            try:
                await stream.aclose()
            except Exception:  # noqa: BLE001, S110  (already closed or broken: either is fine)
                pass


_OUR_FAULT = {errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM}


def _is_our_fault(e: BaseException | None) -> bool:
    """This machine ran out of something, which says nothing about the site."""
    for _ in range(10):
        if e is None:
            return False
        if isinstance(e, OSError) and e.errno in _OUR_FAULT:
            return True
        e = e.__cause__ or e.__context__
    return False


@dataclass
class Result:
    final_url: str
    status: int | None = None
    content_type: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes | None = None
    truncated: bool = False
    elapsed_ms: int = 0
    first_byte_ms: int = 0
    redirect_to: str | None = None   # another onion service: queue it, do not follow
    skipped: str | None = None       # deliberately not downloaded; final
    error: str | None = None         # something went wrong; may be retried
    connected: bool = False          # got at least one HTTP response
    our_fault: bool = False          # the error is this machine's, not the site's


class _Inflate:
    """Bounded decompression (httpx would inflate a whole chunk at once)."""

    def __init__(self, encoding: str):
        self._raw_ok = encoding == "deflate"
        self._z = zlib.decompressobj(31 if encoding in ("gzip", "x-gzip") else 15) if encoding else None

    def feed(self, data: bytes, limit: int) -> bytes:
        if self._z is None:
            return data
        try:
            out = self._z.decompress(data, limit)
        except zlib.error:
            if not self._raw_ok:
                raise
            self._z = zlib.decompressobj(-15)  # servers that send headerless deflate
            out = self._z.decompress(data, limit)
        self._raw_ok = False
        return out


async def _hide_location(r: httpx.Response) -> None:
    """httpx parses the redirect target even when it does not follow it, and raises on a
    malformed one. The site would look unreachable although it answered."""
    if "location" in r.headers:
        r.extensions["location"] = r.headers.pop("location")


async def fetch(url: str, proxy: str, *, max_bytes: int = 3_000_000, max_redirects: int = 5,
                first_byte_s: float = 90, total_s: float = 180) -> Result:
    res = Result(final_url=url)
    onion, t0 = onion_of(url), time.monotonic()
    if onion is None:
        res.skipped = "not an onion address"
        return res
    backend = _Backend()
    try:
        # trust_env=False: proxy environment variables must never bypass Tor.
        transport = httpx.AsyncHTTPTransport(proxy=httpx.Proxy(proxy), verify=_TLS, trust_env=False)
        transport._pool._network_backend = backend  # httpx has no public way to set it
        async with (asyncio.timeout(first_byte_s) as timer,
                    httpx.AsyncClient(transport=transport, trust_env=False, timeout=total_s,
                                      headers=HEADERS, follow_redirects=False,
                                      event_hooks={"response": [_hide_location]}) as client):
            for _ in range(max_redirects + 1):
                async with client.stream("GET", res.final_url) as r:
                    if not res.connected:
                        res.connected = True
                        res.first_byte_ms = int((time.monotonic() - t0) * 1000)
                        timer.reschedule(asyncio.get_running_loop().time() + total_s - (time.monotonic() - t0))
                    res.status = r.status_code
                    res.headers = {k: v[:1000] for k, v in list(r.headers.items())[:60]}
                    location = r.extensions.get("location")
                    if location is not None:
                        res.headers["location"] = location[:1000]
                    if r.status_code in REDIRECTS and location is not None:
                        target = normalize(location, res.final_url)
                        if target and onion_of(target) == onion:
                            res.final_url = target
                            continue
                        res.skipped = "redirect to another site"
                        res.redirect_to = target if target and onion_of(target) else None
                        return res
                    await _read(r, res, max_bytes)
                    return res
            res.skipped = "too many redirects"
    except TimeoutError:
        res.error = "timeout reading page" if res.connected else "timeout connecting"
    except Exception as e:  # noqa: BLE001  (there are endless ways to break a protocol)
        res.error = f"{type(e).__name__}: {e}"[:300]
        res.our_fault = _is_our_fault(e)
    finally:
        await backend.close_all()
        res.elapsed_ms = int((time.monotonic() - t0) * 1000)
        if res.error:
            res.body = None
    return res


async def _read(r: httpx.Response, res: Result, max_bytes: int) -> None:
    res.content_type = r.headers.get("content-type", "")
    kind = res.content_type.split(";")[0].strip().lower()
    encoding = r.headers.get("content-encoding", "").strip().lower()
    if kind and kind not in TEXT_TYPES:
        res.skipped = f"content type {kind[:80]}"
        return
    if encoding not in ("", "identity", "gzip", "x-gzip", "deflate"):
        res.skipped = f"content encoding {encoding[:80]}"
        return
    inflate, buf, checked = _Inflate("" if encoding == "identity" else encoding), bytearray(), False
    async for chunk in r.aiter_raw():
        buf += inflate.feed(chunk, max_bytes + 1 - len(buf))
        if not checked and len(buf) >= 1024:
            checked = True
            if looks_binary(bytes(buf[:1024])):
                res.skipped = "binary data labelled as text"
                return
        if len(buf) > max_bytes:
            del buf[max_bytes:]
            res.truncated = True
            break
    if not checked and looks_binary(bytes(buf)):
        res.skipped = "binary data labelled as text"
        return
    res.body = bytes(buf)
