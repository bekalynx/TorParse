"""Find starting points: the Ahmia search engine and public directories of onion sites."""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from urllib.parse import parse_qs, urlsplit

import httpx
import psycopg
from lxml import html

from . import frontier
from .fetch import HEADERS
from .settings import Settings
from .targets import EXTRA_SEARCHES, NOISY_SEARCHES
from .urls import normalize, onion_of, origin

log = logging.getLogger(__name__)
AHMIA = "https://ahmia.fi/"


_DDC = "https://raw.githubusercontent.com/fastfire/deepdarkCTI/main/"
# Public lists of onion sites. Unfiltered search engines are left out on purpose:
# they mix in child abuse material, which Ahmia removes.
DIRECTORIES = {
    "ahmia-list": f"{AHMIA}onions/",
    "dark.fail": "https://dark.fail/",
    "tor.taxi": "https://tor.taxi/",
    "daunt": "https://daunt.link/",
    "onion.live": "https://onion.live/",
    "ddc-forums": f"{_DDC}forum.md",
    "ddc-markets": f"{_DDC}markets.md",
    "ddc-ransomware": f"{_DDC}ransomware_gang.md",
    "ransomware.live": "https://api.ransomware.live/v2/groups",
}
_ONION = re.compile(r"(?<![a-z0-9])[a-z2-7]{56}\.onion(?![a-z0-9])", re.IGNORECASE)


def queries(targets: list[str]) -> list[str]:
    """Search words from targets: "казах*" is a stem, not something to search for."""
    words = [w for w in targets if not w.endswith("*") and ":" not in w and len(w) > 2 and w not in NOISY_SEARCHES]
    return list(dict.fromkeys(words + [q for w in targets for q in EXTRA_SEARCHES.get(w, [])]))


def parse_directory(page: str) -> list[str]:
    """Front pages of all onion sites named anywhere in a page (HTML, Markdown or JSON)."""
    return [f"http://{h}/" for h in dict.fromkeys(m[0].lower() for m in _ONION.finditer(page))]


def parse_results(page: str) -> list[str]:
    found = []
    for href in html.document_fromstring(page).xpath("//li//h4/a/@href"):
        url = normalize(parse_qs(urlsplit(href).query).get("redirect_url", [href])[0], AHMIA)
        if url and onion_of(url):
            found.append(url)
    return list(dict.fromkeys(found))


def _through_tor(what: str, proxies: list[str], job: Callable[[httpx.Client], list[str]]) -> list[str] | None:
    """Try each Tor instance: exit nodes fail now and then. None if all failed."""
    for proxy in proxies:
        try:
            with httpx.Client(proxy=proxy, timeout=60, follow_redirects=True, trust_env=False, headers=HEADERS) as c:
                return job(c)
        except (httpx.HTTPError, ValueError) as e:
            log.warning("%s via %s: %s", what, proxy, type(e).__name__)
    return None


def search(query: str, proxies: list[str]) -> list[str] | None:
    def job(c: httpx.Client) -> list[str]:
        home = html.document_fromstring(c.get(AHMIA).raise_for_status().text)
        # The search form carries a hidden token that changes over time.
        token = {i.get("name"): i.get("value", "") for i in home.xpath("//form//input[@type='hidden'][@name]")}
        return parse_results(c.get(f"{AHMIA}search/", params={"q": query, **token}).raise_for_status().text)
    return _through_tor("ahmia", proxies, job)


def read_directory(name: str, proxies: list[str]) -> list[str] | None:
    return _through_tor(name, proxies, lambda c: parse_directory(c.get(DIRECTORIES[name]).raise_for_status().text))


async def seed(s: Settings, words: list[str] | None = None) -> int:
    """Queue what Ahmia finds for the words (default: the targets, and all directories)."""
    total = answered = 0
    async with await psycopg.AsyncConnection.connect(s.database_url, autocommit=True) as conn:
        targets = [r[0] for r in await (await conn.execute("SELECT word FROM targets ORDER BY 1")).fetchall()]
        for q in words or queries(targets):
            found = await asyncio.to_thread(search, q, s.proxies)
            if found is None:
                continue
            answered += 1
            new = await frontier.enqueue(conn, [f"{origin(u)}/" for u in found], source=f"ahmia:{q}")
            new += await frontier.enqueue(conn, found, depth=1, priority=1, source=f"ahmia:{q}")
            log.info("%s: %d results, %d new URLs", q, len(found), new)
            total += new
        for name in [] if words else DIRECTORIES:
            found = await asyncio.to_thread(read_directory, name, s.proxies)
            if found is None:
                continue
            answered += 1
            new = 0
            for i in range(0, len(found), 500):  # short transactions: the crawler uses the same rows
                new += await frontier.enqueue(conn, found[i:i + 500], source=f"directory:{name}")
            log.info("directory %s: %d sites, %d new", name, len(found), new)
            total += new
    if not answered:
        raise RuntimeError("no search or directory could be reached through Tor")
    return total
