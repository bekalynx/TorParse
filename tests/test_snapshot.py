import psycopg
import pytest

from torparse import snapshot
from torparse.blobs import BlobStore


def add(conn, blob, site, url):
    conn.execute(
        "INSERT INTO blobs(sha256,size_raw,size_stored) VALUES(%s,400,20) ON CONFLICT DO NOTHING",
        (blob.sha256,),
    )
    uid = conn.execute("INSERT INTO urls(site_id,url) VALUES(%s,%s) RETURNING id", (site, url)).fetchone()[0]
    conn.execute(
        "INSERT INTO pages(url_id,blob_sha,base_url,status,first_seen,last_seen,parser_version,"
        "text_len,links_internal,flags) VALUES (%s,%s,%s,200,now(),now(),1,400,0,'{}')",
        (uid, blob.sha256, url),
    )


def test_snapshot(fresh_db, tmp_path):
    root = tmp_path / "snapshots"
    store = BlobStore(tmp_path / "raw")
    blob = store.put(b"a" * 400)
    with psycopg.connect(fresh_db, autocommit=True) as conn:
        site = conn.execute("INSERT INTO sites(host) VALUES('sample') RETURNING id").fetchone()[0]
        add(conn, blob, site, "one")
        add(conn, blob, site, "two")
        first = snapshot.create(root, store, fresh_db)
        assert (first["urls"], first["bodies"], first["copied"]) == (2, 1, 1)
        store.delete(blob.sha256)
        other = store.put(b"b" * 400)
        add(conn, other, site, "three")
        second = snapshot.create(root, store, fresh_db)
        assert second["urls"] == 3 and second["copied"] == 1
        assert snapshot.read(root, 1, True) == first
        missing = store.put(b"missing")
        add(conn, missing, site, "four")
        store.delete(missing.sha256)
        with pytest.raises(FileNotFoundError):
            snapshot.create(root, store, fresh_db)
        assert snapshot.ids(root) == [1, 2]
        conn.execute("UPDATE sites SET status='quarantined'")
        assert snapshot.create(root, store, fresh_db)["urls"] == 0
    (root / "1/pages.jsonl").write_text("bad")
    with pytest.raises(ValueError, match="manifest"):
        snapshot.read(root, 1, True)
    BlobStore(root / "objects").delete(blob.sha256)
    with pytest.raises(FileNotFoundError):
        snapshot.read(root, 2, True)
