"""Bounded M10.2.2 inputs with character offsets into the original M8 fields."""

import json
import re
from dataclasses import dataclass

# Only textual cues. Domain, phone or language metadata from crawling may be
# absent after redaction. A cue identifies a candidate, not a relevance label.
ANCHOR = re.compile(
    r"\b(?:казах|қазақ|kazakh|qazaq|kazakstan|kazahstan|kasachstan|kazajistán|kazakistan|"
    r"kazachstan|kazachstán|kazaksztán|kazajistan|"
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
    r"\b(?:english|français|deutsch|русский|español|italiano|português|japanese|khmer|korean)\b",
    re.IGNORECASE,
)
_COUNTRY = (
    r"(?:росси[яи]|украин[аы]|бел[ао]рус[ьи]|белорусси[яи]|киргизи[яи]|кыргызстана?|"
    r"армени[яи]|молдов[аы]|польш[аи]|грузи[яи]|узбекистана?|таджикистана?|"
    r"russia|ukraine|belarus|uzbekistan|kyrgyzstan|kirghizstan|tadjikistan|ouzbekistan|"
    r"bangladesh|kenya|jordan|kiribati|panama|georgia|қырғызстан|өзбекстан|эстония)"
)
_SEPARATOR = r"(?:\s*[,/|·•]\s*|\s+(?:(?:и|and|et)\s+)?)"
_LEFT = re.compile(r"\b" + _COUNTRY + _SEPARATOR + r"$", re.IGNORECASE)
_RIGHT = re.compile(_SEPARATOR + _COUNTRY + r"\b", re.IGNORECASE)
_WORD_END = re.compile(r"^\w*")
_KEYWORD = re.compile(r"\b(?:bitcoin|ethereum|monero|tether)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Fragment:
    field: str
    start: int
    end: int
    text: str
    eligible: bool
    mention_only: bool = False


def cues(text, start=0, end=None):
    """Yield original offsets and whether a cue is only part of a list or keyword block."""
    limit = len(text) if end is None else min(len(text), end + 1)
    for match in ANCHOR.finditer(text, start, limit):
        a, b = match.span()
        if end is not None and b > end:
            break
        before = text[max(0, a - 96) : a]
        after = text[b : b + 96]
        if before.lower().endswith("task-") and re.match(r"kazakh\b", text[a : a + 8], re.IGNORECASE):
            continue
        if _LANGUAGE.match(text, a) and (
            len(_MENU.findall(before + " " + after)) >= 2
            or before.lower().endswith(("kk ", "language: ", "язык: "))
            or text[a : a + 24].lower().startswith("қазақша (kk")
        ):
            continue
        # Match the whole inflected country word before testing for adjacent list items.
        after = _WORD_END.sub("", after)
        left, right = _LEFT.search(before), _RIGHT.match(after)
        # A short enumeration followed by a predicate can be a joint news event.
        # Limit the hard restriction to closed lists or longer runs of country names.
        neighbors = 0
        remaining = before
        while left:
            neighbors += 1
            remaining = remaining[: left.start()]
            left = _LEFT.search(remaining)
        remaining = after
        while right:
            neighbors += 1
            remaining = remaining[right.end() :]
            right = _RIGHT.match(remaining)
        listed = neighbors >= 3 or (neighbors == 2 and not remaining.lstrip()[:1].isalpha())
        yield a, listed or len(_KEYWORD.findall(before + " " + after)) >= 7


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
            return Fragment(field, start, end, text[start:end], True)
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
