"""Turn a stored page into structured data. Pure functions: same bytes, same result."""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

from lxml import etree, html

from . import entities
from .guard import decode
from .urls import normalize, onion_of

VERSION = 2  # bump when output changes, then run `torparse reparse`
MAX_LINKS = 5000

_HTML = {"", "text/html", "application/xhtml+xml"}
_INVISIBLE = ("script", "style", "noscript", "template")
_ATTRS = ("href", "value", "content", "title", "alt", "placeholder", "data-clipboard-text", "data-address")
_CHALLENGE = re.compile(r"captcha|ddos|you are human|not a robot|anti-?bot|in (?:the )?queue|"
                        r"капч|не робот|проверка браузера", re.IGNORECASE)
_WORD = re.compile(r"\w+")
_BLANK = re.compile(r"[ \t\r\f\v\xa0]+")
_ENGLISH = {"the", "and", "of", "to", "in", "for", "is", "you", "with", "your", "we", "are", "this", "from"}


@dataclass
class Page:
    title: str | None = None
    description: str | None = None
    generator: str | None = None
    lang: str | None = None
    text: str = ""
    prose: str = ""  # text without drop-down lists, which name every country
    text_simhash: int | None = None
    layout_simhash: int | None = None
    internal: list[str] = field(default_factory=list)
    external: list[str] = field(default_factory=list)
    anchors: dict[str, str] = field(default_factory=dict)
    entities: list[entities.Entity] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def simhash(tokens: list[str], width: int) -> int | None:
    """64-bit similarity hash (as a signed integer, for PostgreSQL)."""
    grams = Counter(" ".join(tokens[i:i + width]) for i in range(max(1, len(tokens) - width + 1))) if tokens else {}
    if not grams:
        return None
    bits = [0] * 64
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8", "replace"), digest_size=8).digest())
        for i in range(64):
            bits[i] += 1 if h >> i & 1 else -1
    return int.from_bytes(sum(1 << i for i in range(64) if bits[i] > 0).to_bytes(8), signed=True)


def language(text: str) -> str | None:
    """Kazakh / Russian / Ukrainian / English by simple evidence, else None."""
    sample = text[:20_000].lower()
    letters = sum(c.isalpha() for c in sample)
    if letters < 40:
        return None
    if sum("а" <= c <= "я" or c in "ёәғқңөұүһіїєґ" for c in sample) > letters * 0.3:
        if sum(c in "әғқңөұүһ" for c in sample) > letters * 0.02:
            return "kk"
        return "uk" if sum(c in "їєґі" for c in sample) > letters * 0.02 else "ru"
    words = _WORD.findall(sample)
    return "en" if sum(w in _ENGLISH for w in words) > len(words) * 0.06 else None


def parse(body: bytes, base_url: str, content_type: str | None = None) -> Page:
    text = decode(body, content_type or "").replace("\x00", "\ufffd")
    if (content_type or "").split(";")[0].strip().lower() not in _HTML:
        p = Page(text=_tidy(text))
        p.prose = p.text
        return _finish(p, text, "")
    try:
        root = html.document_fromstring(text.encode("utf-8", "replace"),
                                        parser=html.HTMLParser(encoding="utf-8", huge_tree=True))
    except (etree.ParserError, etree.XMLSyntaxError):  # empty document
        return _finish(Page(), "", text)
    return _parse_html(root, text, base_url)


def _parse_html(root: html.HtmlElement, source: str, base_url: str) -> Page:
    p = Page()
    p.title = _first(root.xpath("//title//text()"), 300, join=True)
    for el in root.xpath("//meta[@content]"):
        name = (el.get("name") or el.get("property") or "").lower()
        if name == "description" or (name == "og:description" and not p.description):
            p.description = _first([el.get("content")], 500)
        elif name == "generator":
            p.generator = _first([el.get("content")], 100)
    _links(root, base_url, p)
    p.layout_simhash = _layout(root)

    attrs = []
    for el in root.iter(etree.Element):
        attrs += [v[:2000] for a in _ATTRS if (v := el.get(a))]
        if (code := el.get("data-cfemail")) and (mail := _cf_email(code)):
            attrs.append(mail)
    # Contacts also hide in comments and in chat-widget settings (JSON in scripts).
    hidden = [c.text or "" for c in root.iter(etree.Comment)] + root.xpath("//script/text()")
    scripts = len(root.xpath("//script"))
    if root.xpath("//input[translate(@type,'PASWORD','pasword')='password']"):
        p.flags.append("login")
    etree.strip_elements(root, etree.Comment, *_INVISIBLE, with_tail=False)
    p.text = _tidy("\n".join(root.xpath("//body//text()") or root.xpath("//text()")))
    etree.strip_elements(root, "option", with_tail=False)
    p.prose = "\n".join(root.xpath("//body//text()"))
    if len(p.text) < 200 and scripts:
        p.flags.append("needs_js")
    if len(p.text) < 1500 and _CHALLENGE.search(f"{p.title}\n{p.text}\n{chr(10).join(attrs)}"):
        p.flags.append("challenge")
    # One space per line break: a contact label and its value are often in separate tags.
    return _finish(p, f"{p.title or ''}\n{p.description or ''}\n{p.text.replace(chr(10), ' ')}\n" + "\n".join(attrs)
                   + "\n" + _unescape_json("\n".join(hidden)), source)


def _finish(p: Page, searchable: str, source: str) -> Page:
    p.entities = entities.limit(entities.find(searchable) | entities.find(p.text) | entities.find_trackers(source))
    p.lang = language(p.text)
    p.text_simhash = simhash(_WORD.findall(p.text.lower())[:20_000], 3)
    return p


def _links(root: html.HtmlElement, base_url: str, p: Page) -> None:
    base = base_url
    if href := root.xpath("string(//base/@href)"):
        try:
            base = urljoin(base_url, href)
        except ValueError:
            pass
    raw = root.xpath("//a/@href | //area/@href | //iframe/@src | //frame/@src | //link[@rel='next' or @rel='alternate']/@href")
    for c in root.xpath("//meta[translate(@http-equiv,'REFSH','refsh')='refresh']/@content"):
        if m := re.search(r"url\s*=\s*['\"]?([^'\"]+)", c, re.IGNORECASE):
            raw.append(m[1])
    for a in root.iter("a"):
        if (href := a.get("href")) and (u := normalize(href, base)):
            label = " ".join(f"{a.text_content()[:200]} {a.get('title') or ''}".split())
            p.anchors[u] = f"{p.anchors.get(u, '')} {label}"[:300]
    home = onion_of(base_url)
    for url in dict.fromkeys(u for r in raw if (u := normalize(r, base))):
        target = p.internal if onion_of(url) == home else p.external
        if len(target) < MAX_LINKS:
            target.append(url)


def _layout(root: html.HtmlElement) -> int | None:
    tokens = []
    for el in root.iter(etree.Element):
        tokens.append(f"{el.tag}.{' '.join(sorted((el.get('class') or '').split()))}")
        if len(tokens) >= 5000:
            break
    return simhash(tokens, 4)


def _tidy(text: str) -> str:
    return "\n".join(ln for raw in text.split("\n") if (ln := _BLANK.sub(" ", raw).strip()))


def _first(values: list[str], size: int, join: bool = False) -> str | None:
    s = " ".join(" ".join(values if join else values[:1]).split())
    return s[:size] or None


def _unescape_json(s: str) -> str:
    return re.sub(r"\\u00([0-7][0-9a-fA-F])", lambda m: chr(int(m[1], 16)), s.replace("\\/", "/"))


def _cf_email(code: str) -> str | None:
    """Cloudflare hides addresses as XOR-ed hex."""
    try:
        raw = bytes.fromhex(code)
        return bytes(b ^ raw[0] for b in raw[1:]).decode()
    except (ValueError, IndexError):
        return None


def host_of(url: str) -> str:
    return onion_of(url) or urlsplit(url).hostname or ""
