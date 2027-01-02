"""Bounded M10.2 inputs with character offsets into the original M8 fields."""

import json
import re
from dataclasses import dataclass

# Only textual cues. Domain, phone or language metadata from crawling may be
# absent after redaction. A cue identifies a candidate, not a relevance label.
ANCHOR = re.compile(
    r"\b(?:казах|қазақ|kazakh|qazaq|kazakstan|kazahstan|kasachstan|kazajistán|kazakistan|"
    r"алмат|алма[- ]ата|астан|almaty|astana|нур[- ]султан|nur[- ]sultan|"
    r"шымкент|shymkent|караганд|қарағанд|karaganda|qaraghandy|атырау|atyrau|павлодар|pavlodar|"
    r"актобе|ақтөбе|a[kq]tobe|актау|a[kq]tau|тараз|taraz|костана|қостанай|kostanay|"
    r"кызылорд|қызылорда|kyzylorda|өскемен|oskemen|усть-каменогорск|уральск|темиртау|temirtau|"
    r"экибастуз|ekibastuz|талдыкорган|талдықорған|taldykorgan|кокшетау|көкшетау|kokshetau|"
    r"жезказган|жезқазған|zhezkazgan|жанаозен|жаңаөзен|zhanaozen|казпочт|"
    r"(?:kzt|тенге|теңге|tenge|kaspi|halyk[- ]bank|халык[- ]банк)\b)"
    r"|₸|\.kz\b|哈萨克斯坦|カザフスタン|카자흐스탄",
    re.IGNORECASE,
)
SOURCE_TOKENS = 1280


@dataclass(frozen=True)
class Fragment:
    field: str
    start: int
    end: int
    text: str
    eligible: bool


def positions(text):
    """Space out matches and retain early, central and late context even on long pages."""
    hits = []
    for match in ANCHOR.finditer(text):
        if not hits or match.start() - hits[-1] >= 360:
            hits.append(match.start())
    return hits if len(hits) <= 3 else [hits[0], hits[len(hits) // 2], hits[-1]]


def fragment(field, text, start, end):
    # Search with the original left boundary. A cut through a word isn't a new match.
    match = ANCHOR.search(text, start, min(len(text), end + 1))
    return Fragment(field, start, end, text[start:end], bool(match and match.end() <= end))


def windows(doc, hits, width):
    title = doc["title"] or ""
    if title:
        size = min(200, width)
        anchor = ANCHOR.search(title)
        center = anchor.start() if anchor else 0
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
