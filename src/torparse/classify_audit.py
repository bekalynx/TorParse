"""Offline aggregates and optional blind review of M10.2 relevance labels."""

import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import pyarrow.parquet as pq

from .classify_context import positions, windows
from .clean import _MASKS

# Some contact fields do not use @ or a URL. Remove them before masking
# numbers so that an alphanumeric ID does not leave a recognizable suffix.
_CONTACT = re.compile(
    r"\b(?:threema|telegram|signal|jabber|xmpp|wickr|session|телеграм|тг)\s*(?:id\s*)?"
    r"[:=]\s*[@+\w.-]{3,}",
    re.IGNORECASE,
)
_FINGERPRINT = re.compile(r"\b(?:[a-f0-9]{4}[ -]){7,}[a-f0-9]{4}\b", re.IGNORECASE)


ANSWERS = {"p": "primary", "r": "related", "m": "mention", "n": "none", "u": "uncertain"}


def evidence_stats(rows):
    failures = Counter()
    no_candidates = Counter()
    for row in rows:
        if not row["eligible_fragments"]:
            no_candidates[row["model_relevance"] or "invalid"] += 1
        if "unverified_evidence" in row["review_reasons"]:
            if not row["eligible_fragments"]:
                failures["no_candidate"] += 1
            elif not row["evidence_id"]:
                failures["zero_with_candidates"] += 1
            else:
                failures["rejected_nonzero_id"] += 1
    return {"unverified_evidence": failures, "no_candidates_by_prediction": no_candidates}


def review_text(doc):
    """Show equal context regardless of prediction. Suppress terminal controls and re-mask."""
    lines = []
    for f in windows(doc, positions(doc["clean_text"]), 420):
        text = " ".join("".join(c if c.isprintable() else " " for c in f.text).split())
        text = _CONTACT.sub("[handle]", text)
        text = _FINGERPRINT.sub("[id]", text)
        for kind, pattern in _MASKS:
            text = pattern.sub(f"[{kind}]", text)
        text = re.sub(r"(?i)\S*\.onion\b\S*", "[link]", text)
        if text:
            lines.append(text)
    return "\n[…]\n".join(lines)


def review_sample(selected, count, offset=0):
    """Stable slices independent of predictions and existing human labels."""
    if count < 1 or offset < 0:
        raise ValueError("invalid review sample range")
    ordered = sorted(selected, key=lambda r: hashlib.sha256(f"audit:{r[0]}:{r[1]}".encode()).digest())
    return ordered[offset : offset + count]


def review(db, data, selected, documents, count):
    sample = review_sample(selected, count)
    done = set(db.execute("SELECT gid, uid FROM manual"))
    pending = [r for r in sample if r[:2] not in done]
    print("Оцени связь с Казахстаном по фрагментам. При повторном запуске сохраняется тот же набор.")
    for i, doc in enumerate(documents(data, pending, set()), len(sample) - len(pending) + 1):
        print(f"\n[{i}/{len(sample)}]\n{review_text(doc)}")
        while True:
            try:
                answer = (
                    input(
                        "p главная тема · r существенная связь · m упоминание · n нет связи · "
                        "u недостаточно данных · q выход > "
                    )
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt):
                return
            if answer == "q":
                return
            if answer in ANSWERS:
                with db:
                    db.execute(
                        "INSERT INTO manual VALUES (?, ?, ?)",
                        (doc["duplicate_group"], doc["url_id"], ANSWERS[answer]),
                    )
                break


def score(predictions, manual):
    pairs = Counter((label, predictions[key]) for key, label in manual.items() if key in predictions)
    reviewed = sum(pairs.values())
    matches = sum(n for (label, guess), n in pairs.items() if label == guess)
    return {
        "reviewed": reviewed,
        "exact_matches": matches,
        "agreement_pct": round(matches * 100 / reviewed, 2) if reviewed else None,
        "manual_to_model": {f"{a} -> {b}": n for (a, b), n in sorted(pairs.items())},
    }


def audit(dest, report, count, datasets=Path("/datasets")):
    from . import classify, export

    columns = [
        "duplicate_group",
        "url_id",
        "model_relevance",
        "relevance",
        "evidence_id",
        "eligible_fragments",
        "review_reasons",
    ]
    rows = pq.read_table(dest / "labels.parquet", columns=columns).to_pylist()
    predictions = {(r["duplicate_group"], r["url_id"]): r["relevance"] or "invalid" for r in rows}
    if len(predictions) != len(rows) or len(rows) != report["groups"]:
        raise ValueError("missing or duplicate predictions")
    result = {"version": report["version"], "groups": len(rows), **evidence_stats(rows)}
    # Scope human labels to the exact M8 export. Never persist snippets or model predictions.
    fingerprint = hashlib.sha256(json.dumps(report["files"], sort_keys=True).encode()).hexdigest()
    path = dest.parent / f"review-{report['snapshot']}-{fingerprint}.sqlite3"
    manual = {}
    if count:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ValueError("--review requires a private interactive terminal")
        data = export.dataset(datasets, report["snapshot"], None)
        if export.verify(data, report["snapshot"], None)["files"] != report["files"]:
            raise ValueError("review dataset mismatch")
        selected = classify.selection(data, report["limit"], report["balanced"])
        if {r[:2] for r in selected} != predictions.keys():
            raise ValueError("review page selection mismatch")
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS manual (gid INTEGER, uid INTEGER, label TEXT NOT NULL, "
                "PRIMARY KEY (gid, uid))"
            )
            review(db, data, selected, classify.documents, count)
    if path.exists():
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
            manual = {(g, u): label for g, u, label in db.execute("SELECT gid, uid, label FROM manual")}
    result["manual"] = score(predictions, manual)
    return result
