"""What the crawl is looking for, and how strongly a page is about it.

A target is a word or phrase ("uzbekistan", "алма-ата"), a prefix ("казах*"), or
one of: "lang:kk" (page language), "phone:KZ" (phone country), "domain:.kz"
(links and e-mail addresses).
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import unquote, urlsplit

import phonenumbers
import psycopg

from .parse import Page, host_of

# `torparse target add kazakhstan` expands to this. "семей" (a city) is left out:
# it is also the Russian word for "families".
_KAZAKHSTAN = (
    "kazakhstan казахстан қазақстан "
    "kazakh* kazakstan* kazahstan* qazaq* казах* қазақ* almaty алматы алма-ата алмат* astana астана "
    "астане астаны nur-sultan нур-султан* shymkent шымкент* karaganda караганд* қарағанды aktobe "
    "актобе ақтөбе atyrau атырау* aktau актау* pavlodar павлодар* taraz тараз* kostanay костана* "
    "қостанай kyzylorda кызылорд* қызылорда oskemen өскемен усть-каменогорск* уральск* kzt тенге "
    "теңге tenge ₸ kaspi каспи temirtau темиртау* ekibastuz экибастуз* taldykorgan талдыкорган* "
    "талдықорған kokshetau кокшетау көкшетау zhezkazgan жезказган* жезқазған zhanaozen жанаозен* "
    "жаңаөзен aqtobe aqtau qaraghandy халык-банк halyk-bank казпочт* egov.kz lang:kk phone:KZ domain:.kz"
)
PRESETS = {"kazakhstan": _KAZAKHSTAN.split()}
# Searched for, but not proof that a page is about the target. Ahmia also returns pages with
# just one of the words: useful in Russian, only noise in English ("kazakhstan bank").
EXTRA_SEARCHES = {"kazakhstan": [
    "kazakh", "казахстан база", "казахстан паспорт", "казахстан форум", "казахстан магазин", "казахстан карты",
    "казахстан работа", "снг форум",
]}
NOISY_SEARCHES = {"nur-sultan", "halyk-bank"}  # find every page with "sultan" or "bank"
NONE, MENTION, STRONG = 0, 1, 2


def expand(words: Iterable[str]) -> list[str]:
    out: list[str] = []
    for w in words:
        kind, sep, rest = w.strip().partition(":")
        if sep and kind.lower() in ("lang", "phone", "domain") and rest:
            kind, rest = kind.lower(), rest.upper() if kind.lower() == "phone" else rest.lower()
            out.append(f"{kind}:{rest}")
        elif w.strip(" *"):  # an empty word would match everything
            w = " ".join(w.lower().split())
            out += PRESETS.get(w, [w])
    return list(dict.fromkeys(out))


def _pattern(word: str) -> str:
    prefix = word.endswith("*")
    body = r"[\s_-]+".join(map(re.escape, re.split(r"[\s_-]+", word.rstrip("*"))))
    return rf"(?<!\w){body}" + (r"\w*" if prefix else r"(?!\w)")


class Matcher:
    def __init__(self, words: Iterable[str]):
        words = list(words)
        plain = sorted((w for w in words if not w.startswith(("lang:", "phone:", "domain:"))), key=len, reverse=True)
        self._re = re.compile("|".join(map(_pattern, plain)), re.IGNORECASE) if plain else None
        self.langs = {w[5:] for w in words if w.startswith("lang:")}
        self.phones = {w[6:] for w in words if w.startswith("phone:")}
        self.domains = tuple(w[7:] for w in words if w.startswith("domain:"))
        self.active = bool(words)

    @classmethod
    def load(cls, conn: psycopg.Connection) -> Matcher:
        return cls(r[0] for r in conn.execute("SELECT word FROM targets ORDER BY 1"))

    def find(self, text: str) -> list[str]:
        return [m[0].lower() for m in self._re.finditer(text)][:1000] if self._re else []

    def link(self, url: str, anchor: str = "") -> bool:
        """Does a link say that it leads to the target?"""
        p = urlsplit(url)
        return bool(self.find(f"{re.sub(r'[_/+=&.-]', ' ', unquote(p.path + ' ' + p.query))}\n{anchor}"))

    def page(self, p: Page, url: str) -> tuple[int | None, list[str]]:
        """(relevance, what matched). None when no target is set."""
        if not self.active:
            return None, []
        prominent = self.find(f"{p.title or ''}\n{p.description or ''}") + (["url"] if self.link(url) else [])
        body = self.find(p.prose)
        sure = [f"lang:{p.lang}"] if p.lang in self.langs else []
        for kind, value in p.entities:
            if kind == "phone" and self.phones and phone_region(value) in self.phones:
                sure.append(value)
        hosts = [host_of(u) for u in p.external] + [v for k, v in p.entities if k == "email"]
        domains = [h for h in hosts if self.domains and h.endswith(self.domains)]
        hits = sorted(set(prominent + body + sure + domains))[:50]
        if prominent or sure or len(body) >= 3:
            return STRONG, hits
        return (MENTION if hits else NONE), hits


def phone_region(e164: str) -> str | None:
    try:
        return phonenumbers.region_code_for_number(phonenumbers.parse(e164))
    except phonenumbers.NumberParseException:
        return None
