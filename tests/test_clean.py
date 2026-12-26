import json

import pytest
import zstandard

from torparse.blobs import BlobStore
from torparse.clean import clean, language, run
from torparse.snapshot import checksum


def test_clean_markup_and_mask(monkeypatch):
    monkeypatch.setattr("torparse.clean.language", lambda text: "unknown")
    body = """<title>Contact sample@example.org</title><nav>noise</nav>
    <div class="ads">ad</div><script>bad()</script><div hidden>secret</div>
    <form><p>Hello <b>world</b></p><p>Hello world</p></form>
    <p>test@example.com @somebody +7 (700) 123-45-67 https://example.org</p>"""
    result = clean(body.encode(), "text/html")
    assert result["title"] == "Contact [email]"
    assert result["clean_text"] == "Hello world\n[email] [handle] [number] [link]"
    assert result["masked"] == {"email": 2, "link": 1, "handle": 1, "number": 1}
    assert result["quality_flags"] == ["short"]
    assert clean("Текст".encode("cp1251"), "text/plain; charset=cp1251")["clean_text"] == "Текст"


def test_language():
    pytest.importorskip("lingua")
    assert language("123") == "unknown"
    assert (
        language("Қазақстан Республикасының мемлекеттік тілі қазақ тілі. Қазақстанның табиғаты өте әдемі.")
        == "kk"
    )
    assert language("Это пример текста на русском языке, который рассказывает о природе и погоде.") == "ru"


def test_pipeline(tmp_path):
    root = tmp_path / "snapshots"
    output = tmp_path / "cleaned"
    folder = root / "1"
    folder.mkdir(parents=True)
    store = BlobStore(root / "objects")
    blob = store.put(b"<p>hello</p>")
    row = {"sha256": blob.sha256.hex(), "content_type": "text/html", "relevance": 2}
    manifest = folder / "pages.jsonl"
    manifest.write_text("".join(json.dumps(row | {"url_id": i}) + "\n" for i in range(2)))
    info = {"schema": 1, "id": 1, "urls": 2, "manifest_sha256": checksum(manifest)}
    (folder / "info.json").write_text(json.dumps(info))
    assert run(root, output, 1, 1)["urls"] == 1
    result = run(root, output, 1)
    assert result["urls"] == 2 and result["target_languages"] == {"unknown": 2}
    with zstandard.open(output / "1-v1-full/documents.jsonl.zst", "rb") as stream:
        records = [json.loads(line) for line in stream.read().splitlines()]
    assert [r["url_id"] for r in records] == [0, 1]
    assert all(r["clean_text"] == "hello" for r in records)
    with pytest.raises(FileExistsError):
        run(root, output, 1)
    store.delete(blob.sha256)
    with pytest.raises(FileNotFoundError):
        run(root, output, 1, 2)
    assert not (output / "1-v1-2").exists()
    manifest.write_text("changed")
    with pytest.raises(ValueError, match="manifest"):
        run(root, output, 1, 2)
