import json

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
from test_export import prepare
from torparse import clean, export, report


@pytest.mark.parametrize("limit", [None, 2])
def test_report(tmp_path, monkeypatch, limit):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path, limit)
    export.run(*args)
    output = tmp_path / "reports"
    result = report.run(args[2], output, 1, limit)
    dest = export.dataset(output, 1, limit)
    assert json.loads((dest / "report.json").read_text()) == result
    stats = result["stats"]
    assert stats["urls"] == (limit or 4)
    assert stats["target_nonempty_groups"] == stats["target_sites"] == 1
    assert stats["nonempty_groups"] == 1
    assert stats["empty_urls"] == (0 if limit else 1)
    assert stats["near_duplicates"] == (0 if limit else 1)
    assert result["languages"] == [{"code": "ru", "groups": 1, "target_groups": 1}]
    assert result["planning"]["one_vector_per_group_bytes"] == 2048
    page = (dest / "report.html").read_text()
    assert "слово0" not in page and "TorParse" in page
    assert report.run(args[2], output, 1, limit) == result
    (export.dataset(*args[2:]) / "texts.parquet").unlink()
    with pytest.raises(OSError):
        report.run(args[2], output, 1, limit)
    assert (dest / "report.html").read_text() == page
