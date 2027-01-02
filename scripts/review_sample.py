"""Fetch a blind, masked holdout and separate v7/v8 answers from the offline audit image."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def sample(data_root, labels_root, snapshot, limit, offset, count):
    from torparse import classify, export, guard
    from torparse.classify_audit import review_sample, review_text

    data = export.dataset(data_root, snapshot, None)
    files = export.verify(data, snapshot, None)["files"]
    selected = classify.selection(data, limit, True)
    keys = {r[:2] for r in selected}
    if len(keys) != limit or len(selected) != limit:
        raise ValueError("unexpected balanced sample size")
    predictions = {}
    for version in (7, 8):
        folder = classify.destination(labels_root, snapshot, limit, True, version)
        report = classify.read_report(folder)
        expected = {
            "snapshot": snapshot,
            "limit": limit,
            "balanced": True,
            "version": version,
            "files": files,
            "groups": limit,
        }
        if any(report.get(k) != v for k, v in expected.items()):
            raise ValueError("pilot/dataset mismatch")
        rows = classify.pq.read_table(
            folder / "labels.parquet", columns=["duplicate_group", "url_id", "relevance"]
        )
        labels = {(r["duplicate_group"], r["url_id"]): r["relevance"] or "invalid" for r in rows.to_pylist()}
        if len(rows) != limit or labels.keys() != keys:
            raise ValueError("pilot selection mismatch")
        predictions[f"v{version}"] = labels

    subset = review_sample(selected, count, offset)
    excerpts, answers = [], []
    for i, doc in enumerate(classify.documents(data, subset, set()), 1):
        key = doc["duplicate_group"], doc["url_id"]
        text = review_text(doc)
        text = re.sub(r"(?i)\b(?:[\w-]+\.)+[a-z]{2,24}\b\S*", "[link]", text)
        text = re.sub(r"(?i)\b[a-z0-9_=-]{24,}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b", "[id]", text)
        if guard.is_abusive(text):
            text = "[withheld]"
        excerpts.append({"n": i, "text": text})
        answers.append({"n": i, **{v: p[key] for v, p in predictions.items()}})
    if len(excerpts) != count:
        raise ValueError("incomplete sample")
    return {"blind": excerpts, "predictions": answers}


def fetch(host, port):
    if not re.fullmatch(r"[\w\[\].:@-]+", host) or host.startswith("-"):
        raise ValueError("expected SSH host or user@host")
    remote = (
        "cd ~/do/TorParse && docker compose run --rm --no-deps -T --pull never "
        "--entrypoint python classify-audit - --inside"
    )
    command = ["ssh", "-T"]
    if port:
        command.extend(["-p", str(port)])
    result = subprocess.run(
        [*command, host, remote], check=True, input=Path(__file__).read_bytes(), stdout=subprocess.PIPE
    )
    payload = json.loads(result.stdout)
    if set(payload) != {"blind", "predictions"} or any(len(rows) != 50 for rows in payload.values()):
        raise ValueError("invalid sample")
    os.umask(0o077)
    root = Path(__file__).resolve().parents[1] / "data" / "analysis" / "reviews"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="2-v8-holdout-", dir=root))
    for name, rows in payload.items():
        with (out / (name + ".jsonl")).open("x", encoding="utf8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
    print("Saved 50 private holdout excerpts and separate predictions in", out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--inside"]:
        print(json.dumps(sample(Path("/datasets"), Path("/classify"), 2, 1000, 50, 50), ensure_ascii=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("host", help="SSH host or user@host")
        parser.add_argument("-p", type=int, help="SSH port")
        args = parser.parse_args()
        fetch(args.host, args.p)
