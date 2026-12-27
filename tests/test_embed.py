import json

import pytest

np = pytest.importorskip("numpy")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
from test_export import prepare
from torparse import clean, embed, export


class Toy:
    def windows(self, text):
        yield [0], 0, 5
        yield [1], 6, 12

    def encode(self, inputs):
        return np.eye(len(inputs), embed.DIM, dtype=np.float32)


def test_resume_and_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    folder = export.dataset(*args[2:])
    dest = tmp_path / "embeddings"
    index = embed.build(folder, info, dest, None, [Toy(), Toy()], 2, 0)
    assert index["documents"] == 1 and index["chunks"] == 2
    hits = embed.rank(dest, index, Toy().encode([[0], [1]])[1], 5)
    assert len(hits) == 1 and hits[0][1] == 8 and hits[0][0] == 1
    assert embed.snippets(pq.ParquetFile(folder / "texts.parquet"), hits, "")[0]["start"] == 6
    (dest / "index.json").unlink()
    assert embed.build(folder, info, dest, None, [None], 1, 0) == index
    (dest / "000000.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        embed.rank(dest, index, np.ones(embed.DIM), 1)
    with pytest.raises(ValueError, match="incompatible"):
        embed.build(folder, info, dest, 1, [Toy()], 1, 0)


def test_two_workers_and_partial_run(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "SHARD", 2)
    monkeypatch.setattr(embed, "documents", lambda folder: ((i, 1, i, "test message") for i in range(10)))
    info = {"snapshot": 1, "files": {}, "nonempty_groups": 10}

    class Broken(Toy):
        def encode(self, inputs):
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        embed.build(None, info, tmp_path, 7, [Toy(), Broken()], 2, 0)
    assert not (tmp_path / "index.json").exists()
    assert (tmp_path / "000000.json").exists()
    result = embed.build(None, info, tmp_path, 7, [Toy(), Toy()], 2, 0)
    embed.validate(result, info, 7)
    with pytest.raises(ValueError):
        embed.validate(result | {"chunks": 99}, info, 7)
    assert result["documents"] == 7 and result["chunks"] == 14
    assert json.loads((tmp_path / "index.json").read_text()) == result


def test_cpu_encoder(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquery\npassage\n:\nhello\nworld\n")
    tok = BertTokenizerFast(vocab_file=str(vocab))
    tok.save_pretrained(tmp_path)
    model = BertModel(
        BertConfig(
            vocab_size=len(tok),
            hidden_size=embed.DIM,
            num_hidden_layers=1,
            num_attention_heads=12,
            intermediate_size=64,
        )
    )
    model.save_pretrained(tmp_path)
    encoder = embed.Encoder("cpu", tmp_path)
    text = "hello " * 900 + "world"
    chunks = list(encoder.windows(text))
    assert len(chunks) == 3 and chunks[0][2] > chunks[1][1] and chunks[-1][2] == len(text)
    vecs = encoder.encode([chunks[0][0], chunks[-1][0]])
    assert vecs.shape == (2, 768) and np.allclose(np.linalg.norm(vecs, axis=1), 1)
    assert np.isfinite(encoder.query("hello world")).all()


def test_search_repetition_and_query_context():
    query = "Экономика Казахстана"
    preview, n = embed.excerpt("Объявление " * 55 + "Данные об экономике Казахстана за год", query)
    assert "экономике Казахстана" in preview and n == 2
    rows = [
        {"score": 0.83, "excerpt": "Один и тот же баннер!", "term_matches": 0},
        {"score": 0.82, "excerpt": "один и тот же баннер", "term_matches": 0},
        {"score": 0.81, "excerpt": preview, "term_matches": n},
        {"score": 0.80, "excerpt": "International trade", "term_matches": 0},
    ]
    assert embed.select_results(rows, 3) == [rows[0], rows[2], rows[3]]
    assert embed.select_results(rows, 2, True) == [rows[2], rows[0]]
