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


def test_hybrid_diversifies_near_identical_navigation():
    banner = (
        "Добро пожаловать на портал региональных новостей и объявлений. "
        "Выберите интересующий вас регион и подходящий язык. Перейти в меню. "
        "Главная страница раздел {}. Обновите браузер для просмотра этой страницы "
        "или воспользуйтесь другим устройством и повторите попытку позже."
    )
    rows = [
        {"site": 1, "score": 0.833 - i * 0.002, "excerpt": banner.format(label), "term_matches": 1}
        for i, label in enumerate(["Культура", "Общество", "Наука"])
    ]
    article = {"site": 2, "score": 0.819, "excerpt": "Казахстан пересматривает сроки IPO", "term_matches": 1}
    other = {"site": 2, "score": 0.818, "excerpt": "Новый прогноз роста ВВП Казахстана", "term_matches": 1}
    assert embed.select_results(rows + [article, other], 5, True) == [article, rows[0], other]
    assert embed.select_results(rows + [article, other], 3) == rows


def test_hybrid_skips_technical_previews_and_keeps_cross_language_results():
    noise = [
        "Вход Регистрация Что нового? Поиск Новости Вы используете устаревший браузер.",
        "Новые комментарии в каталоге ссылок Рекомендуемый контент Новые сообщения",
        'key:"render",value:function(){var e=this,t=this.props;return o.createElement("a", {x:this.state})}',
        "h1{color:var(--text-strong);margin-top:40px;padding-left:18px;font-size:24px}",
        '{"id":21,"date":"2026","modified":"2026","type":"page"}',
        r"35\u043b\u0441\u0435\u043d\u0434\u0456",
    ]
    rows = [{"site": i, "score": 0.86, "excerpt": text, "term_matches": 0} for i, text in enumerate(noise)]
    useful = {
        "site": 12,
        "score": 0.82,
        "excerpt": "Kazakhstan recorded growth in the transport sector.",
        "term_matches": 0,
    }
    assert embed.select_results(rows + [useful], 5, True) == [useful]
    assert embed.select_results(rows, 5, True) == []
    assert len(embed.select_results(rows, 5)) == 5
    assert not embed.noisy_preview("Новые сообщения о погоде в Алматы. В Астане ожидается снег.")


def test_hybrid_recovers_nonwinning_chunk_outside_vector_top_k(tmp_path):
    import pyarrow as pa

    from torparse.snapshot import checksum

    intro = "Главные новости за день. "
    texts = ["Новости", intro + "В Алматы и Астане изменили маршруты автобусов.", "Новости Алматы и Астаны"]
    path = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"exact_url_id": [11, 22, 33], "clean_text": texts}), path, row_group_size=1)
    file = pq.ParquetFile(path)
    data = np.zeros(3, dtype=embed.DTYPE)
    data["group"] = [11, 22, 22]
    data["row"] = [0, 1, 1]
    data["start"] = [0, 0, len(intro)]
    data["end"] = [7, len(intro), len(texts[1])]
    data["vector"][:, 0] = [0.9, 0.8, 0.7]
    shard = tmp_path / "test.bin"
    data.tofile(shard)
    index = {"shards": [{"file": shard.name, "chunks": 3, "sha256": checksum(shard)}]}
    vector = np.zeros(embed.DIM, dtype=np.float32)
    vector[0] = 1
    query = "Новости Алматы и Астаны"
    assert embed.rank(tmp_path, index, vector, 1)[0][1] == 11
    hits = embed.rank(tmp_path, index, vector, 1, file, query, 2)
    rows = embed.snippets(file, hits, query)
    assert len(rows) == 1 and rows[0]["group"] == 22 and rows[0]["term_matches"] == 2
    assert rows[0]["start"] == len(intro)
    assert not embed.rank(tmp_path, index, vector, 1, file, query, 3)


def test_technical_cases_and_menu():
    assert embed.noisy_preview("header " + "af03" * 10)
    assert embed.noisy_preview("img.removeAttribute('hidden'); el.textContent = other")
    assert embed.noisy_preview("Вы используете устаревший браузер. Последняя активность Обратная связь")
    assert embed.excerpt("Алматы " + "и " * 160 + "Астана", "Алматы Астаны")[1] == 1
