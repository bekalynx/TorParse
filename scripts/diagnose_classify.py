"""Read-only replay of invalid M10.2 pilot rows using the installed classifier."""

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import batched
from pathlib import Path

import pyarrow.parquet as pq

from torparse import classify as c


def failure(answer, row):
    """Use a fixed vocabulary only. Never print generated keys, values or exception messages."""
    if row["status"] == "ok":
        return "parsed"
    if row["status"] == "partial":
        return "invalid label for secondary_topic"
    if row["invalid_reason"] == "json":
        return "json"
    try:
        c.parse_answer(answer)
    except (TypeError, ValueError) as exc:
        message = str(exc)
        if message == "invalid label for secondary_topic" and re.search(
            r'"secondary_topic"\s*:\s*"(other|unknown)"', answer
        ):
            return "secondary_topic_other_or_unknown"
        allowed = {f"invalid label for {key}" for key in c.LABELS}
        allowed.update(
            (
                "duplicate fields",
                "expected an object",
                "unexpected fields",
                "missing summary",
                "missing relevance_reason",
                "invalid evidence_id",
            )
        )
        return message if message in allowed else "other_schema"
    return "other_schema"


class Probe:
    """Reuse the classifier's actual generation and retry path, one document per call."""

    def __init__(self, model):
        self.model = model
        self.source = model.source
        self.prompt = model.prompt

    def generate(self, prompts, diagnostic, *args):
        answers = self.model.generate(prompts, diagnostic, *args)
        self.attempts.append(failure(answers[0], c.decode_answer(answers[0], False)))
        return answers

    def classify(self, docs):
        self.attempts = []
        (row,) = c.Classifier.classify(self, docs)
        return [(row["status"], self.attempts)]


def replay(
    snapshot,
    limit,
    balanced,
    datasets=Path("/datasets"),
    output=Path("/classify"),
    *,
    from_v5=False,
    from_v6=False,
    from_v7=False,
    from_v8=False,
):
    version = next(
        (v for v, flag in [(5, from_v5), (6, from_v6), (7, from_v7), (8, from_v8)] if flag), c.VERSION
    )
    dest = c.destination(output, snapshot, limit, balanced, version)
    report = c.read_report(dest)
    folder = c.export.dataset(datasets, snapshot, None)
    info = c.export.verify(folder, snapshot, None)
    expected = {
        "snapshot": snapshot,
        "version": version,
        "limit": limit,
        "balanced": balanced,
        "revision": c.REVISION,
        "files": info["files"],
    }
    if version == c.VERSION:
        expected["prompt_sha256"] = hashlib.sha256(c.SYSTEM.encode()).hexdigest()
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("pilot, prompt or dataset mismatch")
    rows = pq.read_table(dest / "labels.parquet", columns=["duplicate_group", "url_id", "status"])
    invalid = {(r["duplicate_group"], r["url_id"]) for r in rows.to_pylist() if r["status"] == "invalid"}
    selected = [r for r in c.selection(folder, limit, balanced) if r[:2] in invalid]
    if len(selected) != len(invalid):
        raise ValueError("pilot pages changed")
    stats = {
        "source_version": version,
        "classifier_version": c.VERSION,
        "selected": len(selected),
        "first": Counter(),
        "retry": Counter(),
        "final": Counter(),
    }
    if selected:
        print(f"Replaying {len(selected)} previously invalid groups", flush=True)
        models = [Probe(m) for m in c.load_models()]
        batches = batched(c.documents(folder, selected, set()), 1)
        for _, results in c.classified_batches(models, batches):
            status, attempts = results[0]
            stats["first"][attempts[0]] += 1
            if len(attempts) > 1:
                stats["retry"][attempts[1]] += 1
            stats["final"][status] += 1
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="./tp classify diagnose-invalid")
    parser.add_argument("snapshot", type=int)
    parser.add_argument("--limit", required=True, type=int)
    parser.add_argument("--balanced", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-v5", action="store_true", help="test the current classifier on v5 failures")
    source.add_argument("--from-v6", action="store_true", help="test the current classifier on v6 failures")
    source.add_argument("--from-v7", action="store_true", help="test the current classifier on v7 failures")
    source.add_argument("--from-v8", action="store_true", help="test the current classifier on v8 failures")
    args = parser.parse_args()
    if min(args.snapshot, args.limit) < 1:
        parser.error("snapshot and limit must be positive")
    print(
        json.dumps(
            replay(
                args.snapshot,
                args.limit,
                args.balanced,
                from_v5=args.from_v5,
                from_v6=args.from_v6,
                from_v7=args.from_v7,
                from_v8=args.from_v8,
            ),
            indent=2,
        )
    )
