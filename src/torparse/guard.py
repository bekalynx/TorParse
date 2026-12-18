"""Content guardrails, applied before anything is written to disk."""
from __future__ import annotations

import re

TEXT_TYPES = {"text/html", "application/xhtml+xml", "text/plain", "text/xml", "application/xml",
              "application/json", "application/rss+xml", "application/atom+xml"}

# Media embedded in HTML as base64 is still media: drop the payload, keep the page.
_DATA_URI = re.compile(rb"(data:[a-z0-9.+/-]*(?:;[a-z0-9=_-]+)*;base64,)"
                       rb"(?:[a-z0-9+/=%]|\s+(?=[a-z0-9+/=%]{40}))+", re.IGNORECASE)

_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"RIFF", b"PK\x03\x04", b"%PDF", b"\x1aE\xdf\xa3",
          b"\x1f\x8b", b"Rar!", b"7z\xbc\xaf", b"OggS", b"ID3")

# Child sexual abuse material. Deliberately narrow: many markets mention these
# words in rules that forbid them, so one mention in the body is not enough.
_ABUSE = re.compile(
    r"\bchild\s*porn\w*|\bkiddie\s*porn\w*|\bpa?edo\s*porn\w*|\bpre-?teens?\s+(?:sex|porn|nude)\w*"
    r"|\bcsam\b|\bдетск\w+\s+порн\w+", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:no|not|against|stop|report|anti|без|нет|против|запрещ\w+)\b", re.IGNORECASE)
# Words that make a mention one *against* the material: forum rules, warnings, news of arrests.
# "no" is left out here: on a page it is too common ("no limits").
_AGAINST = re.compile(
    r"\b(?:not|against|forbidden|prohibited|banned|report\w*|stop|anti|arrest\w*|police|convict\w*"
    r"|sentenc\w*|запрещ\w*|недопуст\w*|нельзя|против|борьб\w*|арест\w*|задерж\w*|полици\w*|осужд\w*"
    r"|приговор\w*|сообщ\w*|жалоб\w*)\b", re.IGNORECASE)
_TITLE = re.compile(r"<title[^>]*>(.{0,500}?)</title", re.IGNORECASE | re.DOTALL)
_CHARSET = re.compile(rb"charset=[\"']?([\w-]+)", re.IGNORECASE)
ABUSE_MENTIONS = 5


def looks_binary(head: bytes) -> bool:
    """True if the bytes are media/binary whatever the server's label says."""
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 text
        return False
    return head.startswith(_MAGIC) or head[4:8] == b"ftyp" or b"\x00" in head[:1024]


def strip_embedded_media(body: bytes) -> bytes:
    return _DATA_URI.sub(rb"\1", body)


def decode(body: bytes, content_type: str = "") -> str:
    m = _CHARSET.search(content_type.encode("latin-1", "replace")) or _CHARSET.search(body[:2048])
    if body.startswith((b"\xff\xfe", b"\xfe\xff")):
        return body.decode("utf-16", "replace")
    try:
        return body.decode(m.group(1).decode() if m else "utf-8", "replace")
    except LookupError:
        return body.decode("utf-8", "replace")


def abuse_reason(text: str) -> str | None:
    """"title" or "mentions" if the page itself appears to offer child abuse material, else None."""
    title = _TITLE.search(text)
    if title and _ABUSE.search(title.group(1)) and not _NEGATED.search(title.group(1)):
        return "title"
    n = 0
    for m in _ABUSE.finditer(text):
        if not _AGAINST.search(text, max(0, m.start() - 80), m.end() + 40):
            n += 1
            if n >= ABUSE_MENTIONS:
                return "mentions"
    return None


def is_abusive(text: str) -> bool:
    return abuse_reason(text) is not None
