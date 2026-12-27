import json

import pytest
import zstandard

from torparse import clean, dedup
from torparse.blobs import BlobStore
from torparse.snapshot import checksum

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
from torparse import export


def prepare(root, limit=None):
    source = root / "snapshots"
    folder = source / "1"
    folder.mkdir(parents=True)
    store = BlobStore(source / "objects")
    text = " ".join(f"слово{i}" for i in range(400))
    rows = []
    for uid, body in [(8, text), (2, text), (9, text.replace("слово222 ", "замена ")), (1, "")]:
        blob = store.put(body.encode())
        rows.append(
            {
                "url_id": uid,
                "site_id": uid,
                "page_id": uid + 1,
                "sha256": blob.sha256.hex(),
                "content_type": "text/plain",
                "first_seen": "2026-12-26 16:18:14.858046+00:00",
                "last_seen": "2026-12-26 16:19:14+00:00",
                "lang": None,
                "text_len": len(body),
                "parser_version": 2,
                "relevance": 2 if uid == 2 else None,
            }
        )
    manifest = folder / "pages.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (folder / "info.json").write_text(
        json.dumps({"id": 1, "schema": 1, "urls": 4, "manifest_sha256": checksum(manifest)})
    )
    clean.run(source, root / "cleaned", 1)
    dedup.run(root / "cleaned", root / "dedup", 1, limit)
    return root / "cleaned", root / "dedup", root / "datasets", 1, limit


@pytest.mark.parametrize("limit", [None, 2])
def test_roundtrip(tmp_path, limit, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path, limit)
    info = export.run(*args)
    folder = export.dataset(*args[2:])
    assert export.verify(folder, 1, limit) == info
    urls, texts, groups = [
        export.pq.read_table(folder / f"{name}.parquet").to_pylist() for name in export.FILES
    ]
    assert len(urls) == (limit or 4)
    assert len(texts) == (1 if limit else 3)
    assert texts[0]["clean_text"].startswith("слово0")
    assert urls[0]["first_seen"].microsecond == 858046
    assert urls[1]["exact_url_id"] == 8 and urls[1]["relevance"] == 2
    assert next(g for g in groups if g["duplicate_group"] == 8)["target_urls"] == 1
    if not limit:
        assert urls[2]["match"] == "near" and urls[2]["exact_url_id"] == 9
        assert urls[3]["similarity"] is None
    with pytest.raises(FileExistsError):
        export.run(*args)
    with (folder / "urls.parquet").open("r+b") as f:
        f.seek(8)
        f.write(b"bad")
    with pytest.raises(ValueError, match="verification"):
        export.verify(folder, 1, limit)


def test_reject_mismatched_mapping(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    folder = args[1] / "1-v1-full"
    path = folder / "groups.jsonl.zst"
    with zstandard.open(path, "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    rows[0]["site_id"] = 99
    with zstandard.open(path, "wb") as f:
        f.write("".join(json.dumps(row) + "\n" for row in rows).encode())
    report = json.loads((folder / "report.json").read_text())
    report["output_sha256"] = checksum(path)
    (folder / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="input mismatch"):
        export.run(*args)
    assert not export.dataset(*args[2:]).exists()


def test_multiple_batches_join_in_duckdb(tmp_path):
    from test_dedup import fixture

    cleaned = tmp_path / "cleaned"
    cleaned.mkdir()
    source = fixture(cleaned, [f"example {i % 9000}" for i in range(10000)])
    with zstandard.open(source, "rt", encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    with zstandard.open(source, "wb") as f:
        for row in reversed(rows):
            row.update(
                first_seen="2026-12-26 16:18:14+00:00",
                last_seen="2026-12-26 16:19:14+00:00",
                masked={"link": 1},
                quality_flags=["short"],
                page_id=row["url_id"],
                title="sample",
                parser_version=2,
                lang=None,
                text_len=12,
                content_type="text/plain",
                sha256="a" * 64,
            )
            f.write((json.dumps(row) + "\n").encode())
    info = source.parent / "report.json"
    info.write_text(json.dumps(json.loads(info.read_text()) | {"output_sha256": checksum(source)}))
    dedup.run(cleaned, tmp_path / "dedup", 1)
    export.run(cleaned, tmp_path / "dedup", tmp_path / "datasets", 1)
    folder = tmp_path / "datasets/1-v1-full"
    paths = [str(folder / f"{name}.parquet") for name in export.FILES]
    with export.duckdb.connect() as db:
        counts = db.execute(
            """SELECT count(*), count(DISTINCT duplicate_group), sum(masked['link'])
             FROM read_parquet(?) u JOIN read_parquet(?) t USING(exact_url_id,text_sha256)
             JOIN read_parquet(?) g USING(duplicate_group)""",
            paths,
        ).fetchone()
        assert counts == (10000, 9000, 10000)
