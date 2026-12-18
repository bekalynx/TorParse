"""A fake Tor: a real SOCKS5 server whose .onion sites are Python functions.

It records every hostname requested, which proves that names are handed to the
proxy (never resolved locally) and that forbidden hosts are never contacted.
"""
import asyncio
from collections import Counter, defaultdict


def http(body=b"", status="200 OK", ctype="text/html", **headers):
    if isinstance(body, str):
        body = body.encode()
    h = {"Content-Length": len(body), "Connection": "close", **({"Content-Type": ctype} if ctype else {}),
         **{k.replace("_", "-"): v for k, v in headers.items()}}
    return f"HTTP/1.1 {status}\r\n{''.join(f'{k}: {v}\r\n' for k, v in h.items())}\r\n".encode() + body


class FakeTor:
    """sites[host] = async fn(path, writer) -> bytes | None. Unknown hosts are unreachable."""

    def __init__(self):
        self.sites, self.hosts, self.requests = {}, Counter(), []
        self.active, self.max_active, self.broken, self.sent = Counter(), defaultdict(int), False, Counter()

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._client, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.proxy = f"socks5h://127.0.0.1:{self.port}"
        return self

    async def __aexit__(self, *_):
        self.server.close()

    async def _client(self, r, w):
        host = None
        try:
            _, n = await r.readexactly(2)
            await r.readexactly(n)
            w.write(b"\x05\x00")
            _, _, _, kind = await r.readexactly(4)
            assert kind == 3, "client resolved DNS itself"
            host = (await r.readexactly((await r.readexactly(1))[0])).decode()
            await r.readexactly(2)
            self.hosts[host] += 1
            if self.broken or host not in self.sites:
                w.write(b"\x05\x04\x00\x01" + b"\0" * 6)
                return
            w.write(b"\x05\x00\x00\x01" + b"\0" * 6)
            head = (await r.readuntil(b"\r\n\r\n")).decode()
            method, path, _ = head.split("\r\n")[0].split(" ")
            self.requests.append((method, host, path, head))
            self.active[host] += 1
            self.max_active[host] = max(self.max_active[host], self.active[host])
            try:
                out = await self.sites[host](path, w)
                if out:
                    w.write(out)
                await w.drain()
            finally:
                self.active[host] -= 1
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            w.close()
