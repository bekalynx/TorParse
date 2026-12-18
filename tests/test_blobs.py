from concurrent.futures import ThreadPoolExecutor

import pytest
import zstandard

from torparse.blobs import BlobStore


def test_roundtrip_dedup_and_concurrency(tmp_path):
    store, page = BlobStore(tmp_path), b"<p>hello</p>" * 1000
    with ThreadPoolExecutor(16) as ex:
        blobs = set(ex.map(store.put, [page] * 64))
    assert len(blobs) == 1
    b = blobs.pop()
    assert store.get(b.sha256) == page and b.size_stored < b.size_raw
    assert [p.suffix for p in tmp_path.rglob("*") if p.is_file()] == [".zst"]  # one file, no temp files
    assert store.get(store.put(b"").sha256) == b""


def test_corruption_detected(tmp_path):
    store = BlobStore(tmp_path)
    b = store.put(b"good")
    store.path(b.sha256).write_bytes(zstandard.compress(b"evil"))
    with pytest.raises(OSError, match="corrupt"):
        store.get(b.sha256)


def test_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    def full(_):
        raise OSError(28, "No space left on device")
    store = BlobStore(tmp_path)
    monkeypatch.setattr("os.fsync", full)
    with pytest.raises(OSError, match="No space"):
        store.put(b"page")
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    monkeypatch.undo()
    assert store.get(store.put(b"page").sha256) == b"page"
