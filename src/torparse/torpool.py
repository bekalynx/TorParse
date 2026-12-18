"""Several Tor clients, and knowing when one of them (not the site) is broken."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .fetch import fetch

log = logging.getLogger(__name__)

# Reliable, legitimate onion services: the Tor Project and DuckDuckGo.
PROBES = ("http://2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion/",
          "http://duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion/")
SUSPICIOUS = 5  # connection failures in a row before an instance is probed


@dataclass
class Instance:
    proxy: str
    healthy: bool = True
    streak: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_probe: float = float("-inf")


class TorPool:
    def __init__(self, proxies: list[str], probes: tuple[str, ...] = PROBES, probe_timeout_s: float = 60,
                 recheck_s: float = 15):
        self.instances = [Instance(p) for p in proxies]
        self.probes, self.probe_timeout_s, self.recheck_s = probes, probe_timeout_s, recheck_s

    @property
    def available(self) -> bool:
        return any(i.healthy for i in self.instances)

    def pick(self, site_id: int) -> Instance:
        """The same site always uses the same instance while that one is healthy."""
        n = len(self.instances)
        order = [self.instances[(site_id + k) % n] for k in range(n)]
        return next((i for i in order if i.healthy), order[0])

    def succeeded(self, inst: Instance) -> None:
        inst.streak, inst.healthy = 0, True

    async def at_fault(self, inst: Instance) -> bool:
        """After a failed connection: was it Tor (True) or just the site (False)?"""
        inst.streak += 1
        if inst.healthy and inst.streak < SUSPICIOUS and await self._listening(inst):
            return False
        async with inst.lock:
            if inst.healthy and time.monotonic() - inst.last_probe > self.recheck_s:
                await self._probe(inst)
        return not inst.healthy

    async def monitor(self) -> None:
        """Bring broken instances back once they work again."""
        while True:
            await asyncio.sleep(self.recheck_s)
            for inst in self.instances:
                if not inst.healthy:
                    async with inst.lock:
                        await self._probe(inst)

    async def probe_all(self) -> None:
        await asyncio.gather(*(self._probe(i) for i in self.instances))

    async def _listening(self, inst: Instance) -> bool:
        p = urlsplit(inst.proxy)
        try:
            async with asyncio.timeout(5):
                _, w = await asyncio.open_connection(p.hostname, p.port)
        except OSError:  # includes TimeoutError
            return False
        w.close()
        return True

    async def _probe(self, inst: Instance) -> None:
        ok = False
        if await self._listening(inst):
            results = await asyncio.gather(*(
                fetch(u, inst.proxy, first_byte_s=self.probe_timeout_s, total_s=self.probe_timeout_s)
                for u in self.probes))
            ok = any(r.connected for r in results)
        if ok != inst.healthy:
            log.warning("tor %s is %s", inst.proxy, "working again" if ok else "NOT working")
        inst.healthy, inst.last_probe = ok, time.monotonic()
        if ok:
            inst.streak = 0
