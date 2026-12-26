"""Immutable pilot manifests and a shared local copy of their compressed bodies."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import psycopg
import zstandard
from psycopg.rows import dict_row

from .blobs import BlobStore


def reserve(root, minimum):
    if shutil.disk_usage(root).free < minimum:
        raise OSError("analysis disk free space below MIN_FREE_GB")


def export(path, dsn, minimum):
    # Release the PostgreSQL snapshot before starting filesystem work.
    with psycopg.connect(dsn, row_factory=dict_row) as conn, path.open("wb") as out:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL TIME ZONE 'UTC'")
        stamp = conn.execute("SELECT statement_timestamp() AS stamp").fetchone()["stamp"]
        with conn.cursor(name="manifest") as cursor:
            cursor.execute("SELECT * FROM snapshot_pages ORDER BY sha256, url_id")
            for i, row in enumerate(cursor):
                if i % 1000 == 0:
                    reserve(path.parent, minimum)
                out.write((json.dumps(row, default=str, separators=(",", ":")) + "\n").encode())
    return stamp.isoformat()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bodies(manifest, root, source=None, minimum=0):
    cache = BlobStore(root / "objects")
    previous = None
    urls = unique = added = 0
    with manifest.open("rb") as stream:
        for line in stream:
            urls += 1
            sha = bytes.fromhex(json.loads(line)["sha256"])
            if sha == previous:
                continue
            previous = sha
            dest = cache.path(sha)
            if source and not dest.exists():
                src = source.path(sha)
                reserve(root, minimum + src.stat().st_size)
                dest.parent.mkdir(parents=True, exist_ok=True)
                # A single writer holds the lock. Never publish a partial object.
                part = manifest.parent / ".body.part"
                shutil.copyfile(src, part)
                raw = zstandard.ZstdDecompressor().decompress(part.read_bytes())
                if hashlib.sha256(raw).digest() != sha:
                    raise ValueError(f"source checksum mismatch: {sha.hex()}")
                part.replace(dest)
                added += 1
            else:
                cache.get(sha)  # checks the uncompressed SHA-256
            unique += 1
            if unique % 25000 == 0:
                print(f"verified {unique} bodies, copied {added}", flush=True)
    return urls, unique, added


def ids(root):
    return sorted(int(p.name) for p in root.glob("*") if p.name.isdecimal() and p.is_dir())


def create(root, source, dsn="", minimum=0):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        number = max(ids(root), default=0) + 1
        reserve(root, minimum)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "snapshot"
            stage.mkdir()
            manifest = stage / "pages.jsonl"
            stamp = export(manifest, dsn, minimum)
            print(f"snapshot {number} at {stamp}, checking bodies", flush=True)
            urls, unique, added = bodies(manifest, root, source, minimum)
            info = {
                "id": number,
                "created_at": stamp,
                "schema": 1,
                "selection": "pilot-v1",
                "urls": urls,
                "bodies": unique,
                "copied": added,
                "manifest_sha256": checksum(manifest),
            }
            (stage / "info.json").write_text(json.dumps(info, indent=2) + "\n")
            reserve(root, minimum)
            stage.rename(root / str(number))
            return info


def read(root, number, verify=False):
    folder = root / str(number)
    info = json.loads((folder / "info.json").read_text())
    if verify:
        manifest = folder / "pages.jsonl"
        if info["id"] != number or checksum(manifest) != info["manifest_sha256"]:
            raise ValueError("manifest mismatch")
        if bodies(manifest, root)[:2] != (info["urls"], info["bodies"]):
            raise ValueError("document count mismatch")
    return info


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="./tp snapshot")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("create")
    commands.add_parser("list")
    for name in ("info", "verify"):
        commands.add_parser(name).add_argument("id", type=int)
    args = parser.parse_args()
    root = Path("/analysis/snapshots")
    try:
        if args.command == "list":
            for number in ids(root):
                print(json.dumps(read(root, number)))
            return
        if args.command == "create":
            minimum = int(float(os.environ.get("MIN_FREE_GB", "20")) * 1024**3)
            info = create(root, BlobStore("/archive/blobs"), minimum=minimum)
        else:
            info = read(root, args.id, args.command == "verify")
            if args.command == "verify":
                print("verified")
        print(json.dumps(info, indent=2))
    except (OSError, ValueError, KeyError, psycopg.Error, zstandard.ZstdError) as exc:
        parser.exit(1, f"snapshot failed: {exc}\n")


if __name__ == "__main__":
    main()
