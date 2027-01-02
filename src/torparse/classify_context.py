"""Bounded M10.2.3 inputs with character offsets into the original M8 fields."""

import json
import re
from dataclasses import dataclass

# Only textual cues. Domain, phone or language metadata from crawling may be
# absent after redaction. A cue identifies a candidate, not a relevance label.
ANCHOR = re.compile(
    r"\b(?:казах|қазақ|kazakh|qazaq|kazakstan|kazahstan|kasachstan|kazajistán|kazakistan|"
    r"gazagystan|qazaxıstan|kazachstan|kazachstán|kazaksztán|kazajistan|"
    r"cazaquistão|cazaquistao|kazakstán|казакстан|қозоғистон|qozog[ʻ‘’']iston|"
    r"Ղազախստան|ყაზახეთ|קזחסטן|كازاخستان|قزاقستان|कज़ाख़िस्तान|คาซัคสถาน|"
    r"алмат|алма[- ]ата|астан|almaty|astana|нур[- ]султан|nur[- ]sultan|"
    r"шымкент|shymkent|караганд|қарағанд|karaganda|qaraghandy|атырау|atyrau|павлодар|pavlodar|"
    r"актобе|ақтөбе|a[kq]tobe|актау|a[kq]tau|тараз|taraz|костана|қостанай|kostanay|"
    r"кызылорд|қызылорда|kyzylorda|өскемен|oskemen|усть-каменогорск|уральск(?:а|у|е|ом)?\b|темиртау|temirtau|"
    r"экибастуз|ekibastuz|талдыкорган|талдықорған|taldykorgan|кокшетау|көкшетау|kokshetau|"
    r"жезказган|жезқазған|zhezkazgan|жанаозен|жаңаөзен|zhanaozen|казпочт|"
    r"(?:kzt|тенге|теңге|tenge|kaspi|halyk[- ]bank|халык[- ]банк)\b)"
    r"|₸|\.kz\b|哈萨克斯坦|哈薩克斯坦|カザフスタン|카자흐스탄",
    re.IGNORECASE,
)
SOURCE_TOKENS = 1280

# Avoid treating language selectors and package names as geographic evidence.
_LANGUAGE = re.compile(r"(?:қазақ тілі\b|қазақша\b|kazakh\b|казахский\b)", re.IGNORECASE)
_MENU = re.compile(
    r"\b(?:english|français|deutsch|русский|español|italiano|português|japanese|khmer|korean|"
    r"latviešu|eesti|català|беларуская|oʻzbekcha|türkmençe|azərbaycanca|kurdî|кыргызча|"
    r"belarusian|macedonian|mongolian|kannada|қазақша|українська|polski)\b",
    re.IGNORECASE,
)
_TRANSLATION = re.compile(
    r"(?:\b(?:translations?|localizations?|localisations?)(?:\s+(?:to|for|in|into))?"
    r"|\b(?:translated|localises?|localizes?|documentation|desktop|interface|packages?)\s+(?:in|to|into|for)"
    r"|\b(?:language|locale|язык)\s*[:=]|\bkk|\btask-)\s*$",
    re.IGNORECASE,
)
_LANGUAGE_SUFFIX = re.compile(
    r"(?:kazakh(?:-kde)?-desktop\b|kazakh\s+(?:environment|(?:kde\s+plasma\s+)?desktop|"
    r"translation|localization|locale|speaking people use)\b|қазақша\s*\(kk\b)",
    re.IGNORECASE,
)
_COUNTRY = (
    r"(?:рф|рб|снг|росси[яи]|украин[аы]|бел[ао]рус[ьи]|белорусси[яи]|киргизи[яи]|кыргызстана?|"
    r"армени[яи]|молдов[аы]|польш[аи]|грузи[яи]|узбекистана?|таджикистана?|"
    r"serbia|switzerland|turkey|moldova|norway|iceland|israel|germany|france|usa|spain|brazil|"
    r"russia|ukraine|belarus|uzbekistan|kyrgyzstan|kirghizstan|tadjikistan|ouzbekistan|"
    r"bangladesh|kenya|jordan|kiribati|panama|georgia|қырғызстан|өзбекстан|эстония)"
)
_SEPARATOR = r"(?:\s*[,/|·•–—-]\s*|\s+(?:(?:и|and|et)\s+)?)"
_LEFT = re.compile(r"\b" + _COUNTRY + _SEPARATOR + r"$", re.IGNORECASE)
_RIGHT = re.compile(_SEPARATOR + _COUNTRY + r"\b", re.IGNORECASE)
_WORD_END = re.compile(r"^\w*")
_KEYWORD = re.compile(r"\b(?:bitcoin|ethereum|monero|tether)\b", re.IGNORECASE)
_PRICE = re.compile(r"(?:\d[\d.,]*\s*(?:[$€£₽]|usd\b|eur\b)|[$€£₽]\s*\d+)", re.IGNORECASE)
_PRICE_ITEM = re.compile(
    r"\s*(?:[-–—:]\s*|\(\s*)?(?:цен[аы]\s+)?(?:от\s+|from\s+)?" + _PRICE.pattern, re.IGNORECASE
)
_ANNOTATED = re.compile(r"\b" + _COUNTRY + r"\s*\([^()\n]{1,32}\)", re.IGNORECASE)
_LOCAL_PAIR = re.compile(r"\b(?:almaty|astana|алматы|астана),\s*(?:kazakhstan|казахстан)\b", re.IGNORECASE)
_CITY_PAIR = re.compile(r"\b[A-ZА-Я][a-zа-я]+,\s*[A-ZА-Я][a-zа-я]+\b")
_LIST_END = re.compile(
    r"\s*(?:и (?:не только|др\b|других|всему миру)|автор темы\b|страница \d|etc\b)", re.IGNORECASE
)
_FOCUS_NAME = re.compile(
    r"\b(?:казахстан[аеу]?|қазақстан\w*|kazakhstan|qazaqstan|gazagystan|qazaxıstan|"
    r"ղազախստան\w*|kazachstan|kasachstan|kazajistán|cazaquistão)\b",
    re.IGNORECASE,
)
_FOCUS_PREFIX = re.compile(r"\b(?:в|для|по|из|in|for|pour|au|en|für|para)\s+$", re.IGNORECASE)
_FOCUS_SUFFIX = re.compile(r"\s*(?:archives?\b|архив\b|[|:–—]|$)", re.IGNORECASE)
_OTHER_COUNTRY = re.compile(r"\b" + _COUNTRY + r"\b", re.IGNORECASE)


def _localization(text, a, before, after):
    if not _LANGUAGE.match(text, a):
        return False
    return bool(
        _TRANSLATION.search(before)
        or _LANGUAGE_SUFFIX.match(text, a)
        or len(_MENU.findall(before[-64:] + " " + after[:64])) >= 2
    )


def _list_item(before, after):
    """An enumeration followed by a predicate may describe an international event."""
    count = 0
    while left := _LEFT.search(before):
        count += 1
        before = before[: left.start()]
    while right := _RIGHT.match(after):
        count += 1
        after = after[right.end() :]
    following = after.lstrip()[:1]
    return count >= 2 and (
        not following.isalpha() or bool(_LIST_END.match(after)) or (count >= 4 and following.isupper())
    )


def _weak_context(text, a, b, before, after):
    tail = _WORD_END.sub("", after)
    if _list_item(before, tail):
        return True
    nearby = text[max(0, a - 160) : b + 160]
    if _PRICE_ITEM.match(tail) and len(_PRICE.findall(nearby)) >= 3:
        return True
    # Distinguish a list of city/country pairs from a single local address.
    if (
        any(m.start() <= a < m.end() for m in _LOCAL_PAIR.finditer(text, max(0, a - 20), b + 20))
        and len(_CITY_PAIR.findall(nearby)) >= 3
    ):
        return True
    if tail.lstrip().startswith("(") and len(_ANNOTATED.findall(nearby)) >= 2:
        return True
    if re.search(r"\bbitcoin\s+bitcoin\s+$", before, re.IGNORECASE) and _KEYWORD.match(tail.lstrip()):
        return True
    return len(_KEYWORD.findall(nearby)) >= 10 or len(_KEYWORD.findall(before + " " + tail)) >= 7


def _focused_title(title):
    """A hint for explicit country sections, never an automatic relevance label."""
    heading = title.split("|", 1)[0].strip()
    name = _FOCUS_NAME.search(heading)
    if not name or _OTHER_COUNTRY.search(heading):
        return False
    prefix, suffix = heading[: name.start()], heading[name.end() :]
    return bool(
        (not prefix and _FOCUS_SUFFIX.match(suffix))
        or _FOCUS_PREFIX.search(prefix)
        or re.match(r"\s+archives?\b", suffix, re.IGNORECASE)
        or re.match(r"\s*[,(/]\s*(?:кз|kz|рк)\b", suffix, re.IGNORECASE)
    )


@dataclass(frozen=True)
class Fragment:
    field: str
    start: int
    end: int
    text: str
    eligible: bool
    mention_only: bool = False
    country_title: bool = False


def cues(text, start=0, end=None):
    """Yield original offsets and whether a cue is only part of a list or keyword block."""
    limit = len(text) if end is None else min(len(text), end + 1)
    for match in ANCHOR.finditer(text, start, limit):
        a, b = match.span()
        if end is not None and b > end:
            break
        if end is not None and end < len(text) and text[end].isalnum() and text[b - 1 : end].isalnum():
            # A prefix like "Kazakh" must not qualify a clipped "Kazakhstan".
            continue
        before = text[max(0, a - 96) : a]
        after = text[b : b + 96]
        if not _localization(text, a, before, after):
            yield a, _weak_context(text, a, b, before, after)


def positions(text):
    """Prefer substantive cues, then spread the remaining windows through the document."""
    hits, lists = [], []
    for pos, weak in cues(text):
        bucket = lists if weak else hits
        if not bucket or pos - bucket[-1] >= 360:
            bucket.append(pos)
    if len(hits) >= 3:
        return [hits[0], hits[len(hits) // 2], hits[-1]]
    for pos in lists:
        if all(abs(pos - other) >= 360 for other in hits):
            hits.append(pos)
        if len(hits) == 3:
            break
    return sorted(hits)


def fragment(field, text, start, end):
    # Keep the actual word boundaries even when the context window cuts a word.
    eligible = False
    for _, weak in cues(text, start, end):
        eligible = True
        if not weak:
            return Fragment(
                field,
                start,
                end,
                text[start:end],
                True,
                country_title=field == "title"
                and start == 0
                and _focused_title(text)
                and bool(_FOCUS_NAME.search(text[:end])),
            )
    return Fragment(field, start, end, text[start:end], eligible, eligible)


def windows(doc, hits, width):
    title = doc["title"] or ""
    if title:
        size = min(200, width)
        center = next((pos for pos, _ in cues(title)), 0)
        start = max(0, min(len(title) - size, center - size // 2))
        yield fragment("title", title, start, min(len(title), start + size))

    text = doc["clean_text"]
    if not text:
        return
    if len(text) <= 2 * width:
        yield fragment("clean_text", text, 0, len(text))
        return
    if not hits:
        yield fragment("clean_text", text, 0, 2 * width)
        return
    # Keep an opening for topic context, then merge overlapping evidence windows.
    start, end = 0, width // 2
    for pos in hits:
        left = max(0, min(pos - width // 2, len(text) - width))
        if left > end:
            yield fragment("clean_text", text, start, end)
            start = left
        end = max(end, left + width)
    yield fragment("clean_text", text, start, end)


def serialize(fragments):
    data = {
        "eligible": [i for i, f in enumerate(fragments, 1) if f.eligible],
        "fragments": [{"id": i, "field": f.field, "text": f.text} for i, f in enumerate(fragments, 1)],
    }
    weak = [i for i, f in enumerate(fragments, 1) if f.mention_only]
    if weak:
        data["mention_only"] = weak
    for n, f in enumerate(fragments, 1):
        if f.country_title:
            data["country_title"] = n
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<|", "< |")


def context(doc, tokenizer):
    """Shrink original slices, never decode token IDs back into approximate offsets."""
    text = doc["clean_text"]
    hits = positions(text)
    for width in (800, 480, 256, 128, 64, 32):
        fragments = list(windows(doc, hits, width))
        if len(tokenizer.encode(serialize(fragments), add_special_tokens=False)) <= SOURCE_TOKENS:
            truncated = sum(len(f.text) for f in fragments) < len(text) + len(doc["title"] or "")
            return fragments, truncated
    raise ValueError("cannot fit classification context into token budget")
