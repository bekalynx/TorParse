"""M8.4: offline URL-to-group mapping. Keep the original M8.3 records intact."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from array import array
from contextlib import closing
from itertools import islice
from pathlib import Path

import zstandard

from .snapshot import checksum, reserve

VERSION = 1
THRESHOLD = 0.90
MAX_WORDS = 50_000
WORD = re.compile(r"\w+")


def shingles(text):
    """Bound per-page memory. Oversized and short texts only get exact matching."""
    if len(text) < 300:
        return set()
    words = [m[0] for m in islice(WORD.finditer(text.casefold()), MAX_WORDS + 1)]
    if not 60 <= len(words) <= MAX_WORDS:
        return set()
    return {
        int.from_bytes(hashlib.blake2b(" ".join(words[i : i + 5]).encode(), digest_size=8).digest(), "big")
        for i in range(len(words) - 4)
    }


def bands(values):
    """One-permutation MinHash with 64 bins, eight bands of eight minima."""
    minima = [2**64 - 1] * 64
    for value in values:
        pos = value & 63
        minima[pos] = min(minima[pos], value)
    for i in range(0, 64, 8):
        chunk = minima[i : i + 8]
        if chunk.count(2**64 - 1) <= 4:
            yield hashlib.blake2b(bytes([i]) + array("Q", chunk).tobytes(), digest_size=12).digest()


class Index:
    """Only index representatives so A~B and B~C never imply A~C."""

    def __init__(self, stream):
        self.stream = stream
        self.buckets = {}
        self.locations = {}

    def assign(self, uid, values):
        if len(values) < 50:
            return uid, 1.0
        keys = list(bands(values))
        candidates = {self.buckets[k] for k in keys if k in self.buckets}
        best, score = uid, 0.0
        for candidate in sorted(candidates):
            offset, count = self.locations[candidate]
            if min(count, len(values)) < THRESHOLD * max(count, len(values)):
                continue
            self.stream.seek(offset)
            other = array("Q")
            other.fromfile(self.stream, count)
            overlap = len(values.intersection(other))
            similarity = overlap / (len(values) + count - overlap)
            if similarity >= THRESHOLD and similarity > score:
                best, score = candidate, similarity
        if best != uid:
            return best, score
        self.locations[uid] = self.stream.seek(0, 2), len(values)
        array("Q", values).tofile(self.stream)
        for key in keys:
            self.buckets.setdefault(key, uid)
        return uid, 1.0


def template(text):
    """Shared opening and closing lines are evidence of a template, never a merge rule."""
    lines = [line.strip().casefold() for line in text.splitlines() if line.strip()]
    if len(lines) >= 3 and min(len(lines[0]), len(lines[-1])) >= 20:
        return hashlib.sha256((lines[0] + "\n" + lines[-1]).encode()).hexdigest()
    return None


def ingest(db, source, index, limit, minimum, output):
    db.execute("""CREATE TABLE docs(uid INTEGER PRIMARY KEY, site INTEGER, lang TEXT, target INTEGER,
                  digest TEXT, exact_id INTEGER, gid INTEGER, similarity REAL, pattern TEXT, chars INTEGER)""")
    exact = {}
    count = 0
    with zstandard.open(source, "rt", encoding="utf-8") as stream:
        for line in islice(stream, limit):
            if count % 500 == 0:
                reserve(output, minimum)
            row = json.loads(line)
            uid, text = row["url_id"], row["clean_text"]
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest != row["text_sha256"]:
                raise ValueError(f"cleaned text checksum mismatch for URL {uid}")
            if not text.strip():
                first = group = uid
                score = None
                pattern = None
            else:
                if digest not in exact:
                    group, score = index.assign(uid, shingles(text))
                    exact[digest] = uid, group, score, template(text)
                first, group, score, pattern = exact[digest]
            db.execute(
                "INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    uid,
                    row["site_id"],
                    row["language"],
                    row["relevance"] == 2,
                    digest,
                    first,
                    group,
                    score,
                    pattern,
                    len(text),
                ),
            )
            count += 1
            if count % 5000 == 0:
                print(f"processed {count}", flush=True)
    return count


def publish(db, path):
    db.executescript("""
        CREATE INDEX by_group ON docs(gid);
        CREATE TABLE groupset AS
          SELECT gid, count(*) n, count(DISTINCT site) sites, max(target) target
          FROM docs GROUP BY gid;
        CREATE UNIQUE INDEX grouped ON groupset(gid);
        CREATE TABLE templates AS SELECT pattern FROM docs WHERE pattern IS NOT NULL
          GROUP BY pattern HAVING count(DISTINCT digest) >= 5;
        CREATE UNIQUE INDEX patterns ON templates(pattern);
    """)
    rows = db.execute("""SELECT uid, site, digest, exact_id, gid, similarity, n, sites, t.pattern
                        FROM docs d JOIN groupset USING(gid)
                        LEFT JOIN templates t ON t.pattern=d.pattern ORDER BY uid""")
    with zstandard.open(path, "wb") as out:
        for uid, site, digest, first, group, score, size, sites, pattern in rows:
            kind = (
                "empty"
                if score is None
                else "exact"
                if uid != first
                else "near"
                if uid != group
                else "canonical"
            )
            item = {
                "url_id": uid,
                "site_id": site,
                "text_sha256": digest,
                "exact_url_id": first,
                "duplicate_group": group,
                "is_canonical": uid == group,
                "match": kind,
                "similarity": score,
                "group_size": size,
                "group_sites": sites,
                "template_id": pattern,
            }
            out.write((json.dumps(item, separators=(",", ":")) + "\n").encode())

    def scalar(sql):
        return db.execute(sql).fetchone()[0]

    report = {
        "groups": scalar("SELECT count(*) FROM groupset"),
        "empty": scalar("SELECT count(*) FROM docs WHERE similarity IS NULL"),
        "exact_duplicates": scalar("SELECT count(*) FROM docs WHERE uid != exact_id"),
        "near_duplicates": scalar("SELECT count(*) FROM docs WHERE uid=exact_id AND uid!=gid"),
        "cross_site_groups": scalar("SELECT count(*) FROM groupset WHERE sites>1"),
        "target_urls": scalar("SELECT count(*) FROM docs WHERE target"),
        "target_groups": scalar("SELECT count(*) FROM groupset WHERE target"),
        "templates": scalar("SELECT count(*) FROM templates"),
        "template_urls": scalar("SELECT count(*) FROM docs JOIN templates USING(pattern)"),
        "group_sizes": dict(
            db.execute("""SELECT CASE WHEN n=1 THEN '1' WHEN n<10 THEN '2-9'
              WHEN n<100 THEN '10-99' ELSE '100+' END, count(*) FROM groupset GROUP BY 1""")
        ),
        "languages": {
            lang: {"urls": n, "groups": groups, "duplicates": n - groups}
            for lang, n, groups in db.execute(
                "SELECT lang,count(*),count(DISTINCT gid) FROM docs GROUP BY lang"
            )
        },
    }
    total, saved = db.execute(
        "SELECT sum(chars),sum(CASE WHEN uid!=gid THEN chars ELSE 0 END) FROM docs"
    ).fetchone()
    report["potential_character_savings_pct"] = round(100 * saved / total, 2) if total else 0
    report["nonempty_groups"] = report["groups"] - report["empty"]
    return report


def destination(output, number, limit):
    return output / f"{number}-v{VERSION}-{limit or 'full'}"


def run(root, output, number, limit=None, minimum=0):
    folder = root / f"{number}-v1-full"
    source = folder / "documents.jsonl.zst"
    info = json.loads((folder / "report.json").read_text())
    dest = destination(output, number, limit)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    if (
        info["snapshot"] != number
        or info["version"] != 1
        or info["limit"] is not None
        or checksum(source) != info["output_sha256"]
    ):
        raise ValueError("invalid M8.3 dataset or checksum")
    output.mkdir(parents=True, exist_ok=True)
    reserve(output, minimum)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        path = stage / "groups.jsonl.zst"
        with closing(sqlite3.connect(Path(tmp) / "meta.db")) as db:
            db.execute("PRAGMA temp_store=MEMORY")
            with tempfile.TemporaryFile(dir=tmp) as stream:
                count = ingest(db, source, Index(stream), limit, minimum, output)
            if count != min(info["urls"], limit or info["urls"]):
                raise ValueError("M8.3 row count mismatch")
            report = publish(db, path)
        report.update(
            snapshot=number,
            version=VERSION,
            limit=limit,
            urls=count,
            threshold=THRESHOLD,
            source_sha256=info["output_sha256"],
            output_sha256=checksum(path),
        )
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        reserve(output, minimum)
        stage.rename(dest)
    return report


def main():
    parser = argparse.ArgumentParser(prog="./tp dedup")
    parser.add_argument("action", nargs="?", choices=["report"])
    parser.add_argument("snapshot", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.snapshot < 1 or (args.limit is not None and args.limit < 1):
        parser.error("snapshot and limit must be positive")
    os.umask(0o077)
    output = Path("/dedup")
    try:
        if args.action:
            path = destination(output, args.snapshot, args.limit) / "report.json"
            report = json.loads(path.read_text())
        else:
            report = run(
                Path("/cleaned"),
                output,
                args.snapshot,
                args.limit,
                int(float(os.environ.get("MIN_FREE_GB", "20")) * 1024**3),
            )
            # Keep the end of a long tmux run readable. The report command includes all languages.
            report.pop("languages")
        print(json.dumps(report, indent=2))
    except (OSError, sqlite3.Error, KeyError, ValueError, zstandard.ZstdError) as exc:
        parser.exit(1, f"dedup failed: {exc}\n")


if __name__ == "__main__":
    main()
