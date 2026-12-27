import hashlib
import json

import pytest
import zstandard

from torparse import dedup
from torparse.snapshot import checksum


def fixture(root, texts):
    folder = root / "1-v1-full"
    folder.mkdir()
    source = folder / "documents.jsonl.zst"
    with zstandard.open(source, "wb") as f:
        for i, text in enumerate(texts, 1):
            row = {
                "url_id": i,
                "site_id": i,
                "clean_text": text,
                "language": "en",
                "relevance": 2 if i == 2 else 0,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            f.write((json.dumps(row) + "\n").encode())
    info = {"snapshot": 1, "version": 1, "limit": None, "urls": len(texts), "output_sha256": checksum(source)}
    (folder / "report.json").write_text(json.dumps(info))
    return source


def records(root):
    with zstandard.open(root / "1-v1-full/groups.jsonl.zst", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_groups(tmp_path):
    text = " ".join(f"word{i}" for i in range(400))
    variant = text.replace("word222 ", "changed ")
    source = fixture(tmp_path, [text, text, variant, variant, "short", "short", "", ""])
    out = tmp_path / "out"
    report = dedup.run(tmp_path, out, 1)
    assert report["urls"] == 8 and report["groups"] == 4
    assert report["target_groups"] == 1 and report["cross_site_groups"] == 2
    assert report["exact_duplicates"] == 3 and report["near_duplicates"] == 1
    assert report["empty"] == 2
    rows = records(out)
    assert [r["duplicate_group"] for r in rows] == [1, 1, 1, 1, 5, 5, 7, 8]
    assert rows[2]["match"] == "near" and 0.9 <= rows[2]["similarity"] < 1
    assert rows[3]["exact_url_id"] == 3 and rows[3]["match"] == "exact"
    assert rows[0]["group_size"] == 4 and rows[0]["is_canonical"]
    assert dedup.run(tmp_path, out, 1, 2)["urls"] == 2
    assert dedup.run(tmp_path, tmp_path / "again", 1) == report
    with pytest.raises(FileExistsError):
        dedup.run(tmp_path, out, 1)
    source.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        dedup.run(tmp_path, out, 1, 3)
    assert not (out / "1-v1-3").exists()


def test_shared_template_is_not_a_duplicate(tmp_path):
    docs = [
        f"Welcome to the book review section\nUnique story {i}\nThank you for reading our magazine"
        for i in range(5)
    ]
    fixture(tmp_path, docs)
    report = dedup.run(tmp_path, tmp_path / "out", 1)
    assert report["templates"] == 1 and report["template_urls"] == report["groups"] == 5
    assert len({r["template_id"] for r in records(tmp_path / "out")}) == 1


def test_candidates_require_direct_similarity(tmp_path, monkeypatch):
    monkeypatch.setattr(dedup, "bands", lambda values: [b"same"])
    with (tmp_path / "sets").open("w+b") as stream:
        index = dedup.Index(stream)
        assert index.assign(1, set(range(100)))[0] == 1
        assert index.assign(2, set(range(5, 105)))[0] == 1
        assert index.assign(3, set(range(10, 110)))[0] == 3
