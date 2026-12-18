"""URL normalisation: the first de-duplication layer."""
from __future__ import annotations

import re
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

MAX_URL = 2000  # also keeps the unique index under PostgreSQL's row limit
_ONION = re.compile(r"(?:^|\.)([a-z2-7]{56}\.onion)$")
_NOISE = re.compile(r"(?:utm_\w+|fbclid|gclid|phpsessid|jsessionid|sessionid|session_id|sid)", re.IGNORECASE)
_HOST = re.compile(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*")
_SAFE = "/%:@!$&'()*+,;=~-._?[]"


def normalize(url: str, base: str | None = None) -> str | None:
    """Canonical http(s) URL, or None if unusable.

    Percent-escapes are kept as they are: decoding would corrupt URLs that use
    non-UTF-8 encodings such as cp1251, common on Russian-language sites.
    """
    try:
        p = urlsplit(urljoin(base, url.strip()) if base else url.strip())
        host, port = p.hostname, p.port
        p.geturl().encode()  # lone surrogates (broken markup) cannot be stored
    except ValueError:
        return None
    if p.scheme not in ("http", "https") or not host:
        return None
    host = host.rstrip(".")
    if not _HOST.fullmatch(host):
        return None
    if port and port != {"http": 80, "https": 443}[p.scheme]:
        host = f"{host}:{port}"
    path = re.sub(r";jsessionid=[^/]*", "", p.path, flags=re.IGNORECASE)
    path = re.sub(r"/{2,}", "/", path) or "/"
    if "/." in path:
        path = re.sub(r"/{2,}", "/", urlsplit(urljoin("http://x/", path)).path) or "/"
    query = quote(p.query, safe=_SAFE)
    query = "&".join(sorted(q for q in query.split("&") if q and not _NOISE.fullmatch(q.split("=", 1)[0])))
    out = urlunsplit((p.scheme, host, quote(path, safe=_SAFE), query, ""))
    return out if len(out) <= MAX_URL and out.isascii() else None


def onion_of(url: str) -> str | None:
    """The v3 onion address a URL belongs to (subdomains folded), else None."""
    m = _ONION.search(urlsplit(url).hostname or "")
    return m.group(1) if m else None


def origin(url: str) -> str:
    return "/".join(url.split("/", 3)[:3])


_HEXISH = re.compile(r"(?<![0-9a-z])(?=[0-9a-f-]*\d)(?=[0-9-]*[a-f])[0-9a-f]{8,}(?:-[0-9a-f]{4,})*(?![0-9a-z])", re.IGNORECASE)
# Links that change something, or only re-sort what we already have.
_POINTLESS = re.compile(
    r"/(?:log-?(?:in|out)|sign-?(?:in|up|out)|register|cart|basket|checkout|wishlist|my-account|lost-?password)"
    r"(?:[/.?]|$)"
    r"|[?&](?:add[-_]to[-_]\w+|remove_item|replytocom|sort(?:_?by)?|order(?:_?by)?|dir|filter\w*|min_price|max_price"
    r"|print|share|action=(?:log|reg|del|add|buy)\w*)(?:=|&|$)", re.IGNORECASE)


def template(url: str) -> str:
    """The shape of a URL: numbers, hashes and the query removed. Endless calendars,
    filters and paginations share one template, which is capped."""
    p = urlsplit(url)
    return re.sub(r"\d+", "{n}", _HEXISH.sub("{h}", p.path))[:500] + ("?" if p.query else "")


def worth_following(url: str) -> bool:
    return not is_media(url) and not _POINTLESS.search(url)


_MEDIA_EXT = (
    "jpg jpeg jpe png gif webp bmp svg ico tif tiff avif heic mp4 m4v mkv avi mov webm wmv flv mpg mpeg 3gp"
    " mp3 wav ogg oga flac m4a aac zip rar 7z tar gz tgz bz2 xz zst iso img exe msi apk dmg deb rpm jar bin"
    " torrent pdf doc docx xls xlsx ppt pptx odt epub djvu woff woff2 ttf otf eot css js mjs map")
_MEDIA = frozenset(_MEDIA_EXT.split())


def is_media(url: str) -> bool:
    """True if the file extension says this is not a text page."""
    name = urlsplit(url).path.rsplit("/", 1)[-1]
    return "." in name and name.rsplit(".", 1)[-1].lower() in _MEDIA
