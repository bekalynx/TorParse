"""Offline M8.5 export. All identifiers are local to the selected snapshot."""

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime
from itertools import islice
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from .snapshot import checksum, reserve

VERSION = 1
ID = pa.int64()
STR = pa.string()
TIME = pa.timestamp("us", tz="UTC")
URLS = pa.schema(
    {
        "url_id": ID,
        "site_id": ID,
        "page_id": ID,
        "sha256": STR,
        "text_sha256": STR,
        "first_seen": TIME,
        "last_seen": TIME,
        "content_type": STR,
        "parser_version": ID,
        "title": STR,
        "lang": STR,
        "language": STR,
        "relevance": ID,
        "text_len": ID,
        "quality_flags": pa.list_(STR),
        "masked": pa.map_(STR, ID),
        "exact_url_id": ID,
        "duplicate_group": ID,
        "is_canonical": pa.bool_(),
        "match": STR,
        "similarity": pa.float64(),
        "group_size": ID,
        "group_sites": ID,
        "template_id": STR,
    }
)
TEXTS = pa.schema({"exact_url_id": ID, "text_sha256": STR, "clean_text": STR})
FILES = ("urls", "texts", "groups")


def dataset(root, number, limit):
    return root / f"{number}-v{VERSION}-{limit or 'full'}"


def load_input(folder, filename, number, limit):
    report = json.loads((folder / "report.json").read_text())
    if (report["snapshot"], report["version"], report["limit"]) != (number, 1, limit):
        raise ValueError(f"wrong input version or selection in {folder}")
    path = folder / filename
    print(f"checking {path.name}", flush=True)
    if checksum(path) != report["output_sha256"]:
        raise ValueError(f"checksum mismatch in {filename}")
    return path, report


def write_rows(stage, source, mapping, limit, expected, minimum):
    # M8.4 is URL-sorted. M8.3 is body-sorted. Only the small mapping stays in memory.
    index = {}
    with zstandard.open(mapping, "rt", encoding="utf8") as rows:
        for line in rows:
            item = json.loads(line)
            uid = item["url_id"]
            if uid in index:
                raise ValueError(f"duplicate URL {uid} in M8.4")
            index[uid] = item
    if len(index) != expected:
        raise ValueError("mapping size mismatch")
    urls, texts = [], []
    count = buffered = 0
    with (
        pq.ParquetWriter(stage / "urls.parquet", URLS, compression="zstd") as uw,
        pq.ParquetWriter(
            stage / "texts.parquet", TEXTS, compression="zstd", use_dictionary=False, write_statistics=False
        ) as tw,
        zstandard.open(source, "rt", encoding="utf8") as rows,
    ):
        for line in islice(rows, limit):
            doc = json.loads(line)
            uid = doc["url_id"]
            link = index.pop(uid, None)
            text = doc.pop("clean_text")
            digest = hashlib.sha256(text.encode()).hexdigest()
            if (
                not link
                or link["site_id"] != doc["site_id"]
                or digest != link["text_sha256"]
                or digest != doc["text_sha256"]
            ):
                raise ValueError(f"input mismatch at URL {uid}")
            for field in ("first_seen", "last_seen"):
                doc[field] = datetime.fromisoformat(doc[field])
                if doc[field].tzinfo is None:
                    raise ValueError(f"timestamp without time zone at URL {uid}")
            urls.append(doc | link)
            if uid == link["exact_url_id"]:
                texts.append({"exact_url_id": uid, "text_sha256": digest, "clean_text": text})
            count += 1
            buffered += len(line)
            if buffered >= 16_000_000 or len(urls) >= 8192 or count == expected:
                reserve(stage, minimum)
                uw.write_table(pa.Table.from_pylist(urls, schema=URLS))
                if texts:
                    tw.write_table(pa.Table.from_pylist(texts, schema=TEXTS))
                urls.clear()
                texts.clear()
                buffered = 0
            if count % 25000 == 0:
                print(f"exported {count}", flush=True)
    if index or count != expected:
        raise ValueError("missing M8.3 records")


def summarize(stage, report):
    # Read only metadata columns. Never aggregate large text strings in memory.
    with duckdb.connect(
        config={
            "threads": 2,
            "memory_limit": "2GB",
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
        }
    ) as db:
        db.read_parquet(str(stage / "urls.parquet")).create_view("urls")
        db.read_parquet(str(stage / "texts.parquet")).create_view("texts")
        if db.execute("""SELECT count(*) FROM urls u LEFT JOIN texts t USING (exact_url_id, text_sha256)
                         WHERE t.exact_url_id IS NULL OR is_canonical != (url_id=duplicate_group)""").fetchone()[
            0
        ]:
            raise ValueError("invalid text or canonical reference")
        db.execute("""CREATE TEMP TABLE grouped AS
            SELECT duplicate_group, count(*) AS urls, count(DISTINCT site_id) AS sites,
                   count(*) FILTER (WHERE relevance=2) AS target_urls,
                   count(*) FILTER (WHERE is_canonical) AS representatives,
                   bool_and("match"='empty') AS is_empty,
                   min(group_size) AS smallest, max(group_size) AS largest
            FROM urls GROUP BY duplicate_group""")
        counts = db.execute("""SELECT count(*), count(*) FILTER (WHERE target_urls>0),
            count(*) FILTER (WHERE NOT is_empty), count(*) FILTER
            (WHERE representatives!=1 OR urls!=smallest OR urls!=largest) FROM grouped""").fetchone()
        if counts != (report["groups"], report["target_groups"], report["nonempty_groups"], 0):
            raise ValueError("group totals or representatives disagree with M8.4")
        db.sql(
            "SELECT duplicate_group, urls, sites, target_urls, is_empty FROM grouped ORDER BY duplicate_group"
        ).write_parquet(str(stage / "groups.parquet"), compression="zstd")


def metadata(folder):
    result = {}
    for name in FILES:
        path = folder / f"{name}.parquet"
        result[name] = {
            "rows": pq.read_metadata(path).num_rows,
            "bytes": path.stat().st_size,
            "sha256": checksum(path),
        }
    return result


def run(cleaned, dedup, output, number, limit=None, minimum=0):
    dest = dataset(output, number, limit)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    mapping, report = load_input(dataset(dedup, number, limit), "groups.jsonl.zst", number, limit)
    source, clean = load_input(dataset(cleaned, number, None), "documents.jsonl.zst", number, None)
    if report["source_sha256"] != clean["output_sha256"] or report["urls"] != min(
        clean["urls"], limit or clean["urls"]
    ):
        raise ValueError("M8.4 does not match M8.3")
    output.mkdir(parents=True, exist_ok=True)
    reserve(output, minimum)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        write_rows(stage, source, mapping, limit, report["urls"], minimum)
        summarize(stage, report)
        files = metadata(stage)
        if files["texts"]["rows"] != report["urls"] - report["exact_duplicates"]:
            raise ValueError("unexpected number of distinct text records")
        info = {
            "snapshot": number,
            "version": VERSION,
            "limit": limit,
            "clean_sha256": clean["output_sha256"],
            "dedup_sha256": report["output_sha256"],
            "nonempty_groups": report["nonempty_groups"],
            "target_groups": report["target_groups"],
            "files": files,
        }
        (stage / "report.json").write_text(json.dumps(info, indent=2) + "\n")
        reserve(output, minimum)
        stage.rename(dest)
    return info


def verify(folder, number, limit):
    info = json.loads((folder / "report.json").read_text())
    if (info["snapshot"], info["version"], info["limit"]) != (number, VERSION, limit) or metadata(
        folder
    ) != info["files"]:
        raise ValueError("Parquet verification failed")
    return info


def main():
    parser = argparse.ArgumentParser(prog="./tp export")
    parser.add_argument("action", nargs="?", choices=["verify"])
    parser.add_argument("snapshot", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.snapshot < 1 or (args.limit is not None and args.limit < 1):
        parser.error("snapshot and limit must be positive")
    os.umask(0o077)
    output = Path("/datasets")
    try:
        if args.action:
            info = verify(dataset(output, args.snapshot, args.limit), args.snapshot, args.limit)
            print("verified")
        else:
            info = run(
                Path("/cleaned"),
                Path("/dedup"),
                output,
                args.snapshot,
                args.limit,
                int(float(os.environ.get("MIN_FREE_GB", "20")) * 1024**3),
            )
        print(json.dumps(info, indent=2))
    except (OSError, ValueError, KeyError, duckdb.Error, zstandard.ZstdError) as exc:
        parser.exit(1, f"export failed: {exc}\n")


if __name__ == "__main__":
    main()
