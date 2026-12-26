"""Offline M8.3. Produce one cleaned record per URL from a verified snapshot."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from functools import cache
from itertools import islice
from pathlib import Path

import zstandard
from lxml import etree, html

from .blobs import BlobStore
from .guard import decode
from .snapshot import checksum, read, reserve

VERSION = 1
_DROP = (
    "head",
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "footer",
    "aside",
    "textarea",
    "iframe",
    "svg",
    "canvas",
    "select",
    "button",
    "dialog",
)
_NOISE = {
    "ad",
    "ads",
    "advert",
    "advertisement",
    "banner-ad",
    "cookie-banner",
    "cookie-consent",
    "menu",
    "navbar",
    "pagination",
    "sidebar",
    "breadcrumbs",
    "social-share",
}
_BLOCK = {"p", "div", "section", "article", "br", "li", "tr", "h1", "h2", "h3", "h4", "blockquote"}
_MASKS = (
    ("link", re.compile(r"(?i)(?:https?://|www\.)\S+")),
    ("email", re.compile(r"(?<![\w.+%-])[\w.+%-]{1,128}@[\w.-]+\.[\w-]+")),
    ("handle", re.compile(r"@[\w.]{2,}")),
    ("number", re.compile(r"\+?\d(?:[ ().\-]{0,5}\d){6,}")),
)


@cache
def detector():
    from lingua import LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()


def language(text):
    sample = text[:4000]
    if sum(c.isalpha() for c in sample) < 40:
        return "unknown"
    ranks = detector().compute_language_confidence_values(sample)
    if not ranks or ranks[0].value < 0.6:
        return "unknown"
    return ranks[0].language.iso_code_639_1.name.lower()


def extract(body, content_type):
    source = decode(body, content_type).replace("\x00", "\ufffd")
    if content_type.partition(";")[0].strip().lower() == "text/plain":
        return "", source
    try:
        root = html.document_fromstring(
            source.encode("utf8", "replace"), parser=html.HTMLParser(encoding="utf8", no_network=True)
        )
    except (etree.ParserError, etree.XMLSyntaxError):
        return "", ""
    title = root.findtext(".//title") or ""
    etree.strip_elements(root, etree.Comment, *_DROP, with_tail=False)
    for node in root.xpath("//*[@class or @id or @role or @hidden or @aria-hidden]"):
        names = set(node.get("class", "").lower().split()) | {node.get("id", "").lower()}
        if node.getparent() is not None and (
            names & _NOISE
            or node.get("role") in ("navigation", "banner", "contentinfo")
            or "hidden" in node.attrib
            or node.get("aria-hidden") == "true"
        ):
            node.drop_tree()
    parts = []
    for event, el in etree.iterwalk(root, events=("start", "end")):
        if el.tag in _BLOCK:
            parts.append("\n")
        if event == "start":
            parts.append(el.text or "")
        else:
            if el.tag in ("td", "th"):
                parts.append(" ")
            parts.append(el.tail or "")
    return title, "".join(parts)


def clean(body, content_type):
    title, raw = extract(body, content_type)
    short_lines = set()
    lines = []
    for line in raw.splitlines():
        line = " ".join(line.split())
        if not line or line in short_lines:
            continue
        if len(line) <= 120:
            short_lines.add(line)
        lines.append(line)
    text = "\n".join(lines)
    title = " ".join(title.split())
    masks = {}
    for kind, pattern in _MASKS:
        text, n = pattern.subn(f"[{kind}]", text)
        title, m = pattern.subn(f"[{kind}]", title)
        if n + m:
            masks[kind] = n + m
    prose = re.sub(r"\[(?:link|email|number|handle)\]", "", text)
    flags = []
    if len(prose.strip()) < 300:
        flags.append("short")
    if sum(c.isalpha() for c in prose) < 0.35 * len(prose):
        flags.append("few_letters")
    if prose.count("\ufffd") > len(prose) * 0.01:
        flags.append("encoding")
    return {
        "title": title[:300],
        "clean_text": text,
        "language": language(prose),
        "quality_flags": flags,
        "masked": masks,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def run(root, output, number, limit=None, minimum=0):
    info = read(root, number)
    manifest = root / str(number) / "pages.jsonl"
    if info["id"] != number or info["schema"] != 1 or checksum(manifest) != info["manifest_sha256"]:
        raise ValueError("invalid snapshot manifest")
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{number}-v{VERSION}-{limit or 'full'}"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    store = BlobStore(root / "objects")
    languages, flags, masked, targets = Counter(), Counter(), Counter(), Counter()
    count = chars = flagged = 0
    previous = None
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        path = stage / "documents.jsonl.zst"
        with manifest.open("rb") as rows, zstandard.open(path, "wb") as out:
            for line in islice(rows, limit):
                if count % 100 == 0:
                    reserve(output, minimum)
                row = json.loads(line)
                key = (row["sha256"], row["content_type"] or "")
                if key != previous:
                    record = clean(store.get(bytes.fromhex(key[0])), key[1])
                    previous = key
                out.write((json.dumps(row | record, ensure_ascii=False) + "\n").encode())
                count += 1
                chars += len(record["clean_text"])
                languages[record["language"]] += 1
                if row["relevance"] == 2:
                    targets[record["language"]] += 1
                flags.update(record["quality_flags"])
                flagged += bool(record["quality_flags"])
                masked.update(record["masked"])
                if count % 5000 == 0:
                    print(f"processed {count}", flush=True)
        if count != min(info["urls"], limit if limit is not None else info["urls"]):
            raise ValueError("snapshot URL count mismatch")
        report = {
            "snapshot": number,
            "version": VERSION,
            "limit": limit,
            "urls": count,
            "characters": chars,
            "languages": languages,
            "target_languages": targets,
            "flagged_urls": flagged,
            "flags": flags,
            "masked": masked,
            "manifest_sha256": info["manifest_sha256"],
            "output_sha256": checksum(path),
        }
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        reserve(output, minimum)
        stage.rename(dest)
    return report


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="./tp clean")
    parser.add_argument("snapshot", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.snapshot < 1 or (args.limit is not None and args.limit < 1):
        parser.error("snapshot and limit must be positive")
    try:
        report = run(
            Path("/snapshots"),
            Path("/cleaned"),
            args.snapshot,
            args.limit,
            int(float(os.environ.get("MIN_FREE_GB", "20")) * 1024**3),
        )
    except (ValueError, OSError, KeyError, zstandard.ZstdError) as exc:
        parser.exit(1, f"clean failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
