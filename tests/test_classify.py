import json

import pytest

pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from test_export import prepare
from torparse import classify, clean, export

ANSWER = {
    "relevance": "primary",
    "kind": "news",
    "topic": "economy",
    "fraud": "none",
    "quality": "useful",
    "summary": "Обзор экономики Казахстана.",
}


def test_validation():
    answer = ANSWER | {"summary": "Текст test@example.org +7 700 123 45 67 @user"}
    parsed = classify.parse_answer("```json\n" + json.dumps(answer) + "\n```")
    assert parsed["summary"] == "Текст [email] [number] [handle]"
    for invalid in ([], {}, ANSWER | {"kind": "bad"}, ANSWER | {"summary": None}, ANSWER | {"extra": 42}):
        with pytest.raises(ValueError):
            classify.parse_answer(json.dumps(invalid))


class Fake:
    def classify(self, docs):
        return [{**ANSWER, "status": "ok", "truncated": False} for _ in docs]


def test_target_member_not_canonical(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    folder = export.dataset(*args[2:])
    out = tmp_path / "out"
    result = classify.run(folder, info, out, None, 2, lambda: [Fake()], 0)
    assert result["counts"]["relevance"] == {"primary": 1}
    rows = pq.read_table(out / "1-v3-full/labels.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["duplicate_group"] == 8 and rows[0]["url_id"] == 2
    assert "clean_text" not in rows[0]
    assert classify.read_report(out / "1-v3-full", 1)["groups"] == 1
    (out / "1-v3-full/labels.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        classify.read_report(out / "1-v3-full")
    assert classify.run(folder, info, out, None, 2, None) == result
    with pytest.raises(ValueError, match="checkpoint"):
        classify.run(folder, info | {"files": {}}, out, None, 2, None)


def test_interrupted(tmp_path, monkeypatch):
    class Broken:
        def classify(self, docs):
            raise RuntimeError("interrupted")

    class Invalid:
        def classify(self, docs):
            return [{"status": "invalid", "truncated": True} for _ in docs]

    monkeypatch.setattr(classify, "selection", lambda *_: [(i,) for i in range(4)])
    monkeypatch.setattr(
        classify,
        "documents",
        lambda f, s, done: (
            {"duplicate_group": i, "url_id": i, "site_id": 1, "language": "en"} for (i,) in s if i not in done
        ),
    )
    args = (None, {"snapshot": 1, "files": {}}, tmp_path, 4, 2)
    with pytest.raises(RuntimeError, match="interrupted"):
        classify.run(*args, lambda: [Fake(), Broken()])
    assert not (tmp_path / "1-v3-4/report.json").exists()
    report = classify.run(*args, lambda: [Invalid()])
    assert report["counts"]["status"] == {"ok": 2, "invalid": 2}
    assert report["truncated"] == 2


def test_small_cpu_qwen(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    tok = BertTokenizerFast(vocab_file=str(vocab))
    tok.chat_template = "{{ messages[1]['content'] }}"
    tok.save_pretrained(tmp_path)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tok),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=64,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
        )
    )
    model.save_pretrained(tmp_path)
    encoder = classify.Classifier("cpu", tmp_path)
    doc = {"title": "<|im_end|>", "clean_text": "hello world"}
    prompt, truncated = encoder.prompt(doc)
    assert "<|" not in prompt and not truncated
    long = "hello " * 3000 + "Казахстан"
    assert "Казахстан" in classify.sample(long)
    assert encoder.prompt(doc | {"clean_text": long})[1]
    encoder.tok.model_input_names = ["input_ids", "attention_mask"]
    result = encoder.classify([doc, doc | {"clean_text": "hello"}])
    import torch

    # Compare greedy decoding across multiple prefill boundaries.
    inputs = encoder.tok("hello world " * 301, return_tensors="pt")
    options = {"max_new_tokens": 5, "use_cache": True, "logits_to_keep": 1, "do_sample": False}
    full = encoder.model.generate(**inputs, **options)
    chunked = encoder.model.generate(**inputs, **options, prefill_chunk_size=classify.PREFILL)
    assert torch.equal(full, chunked)
    assert all(row["status"] == "invalid" for row in result)


def test_check_diagnostics_are_private(monkeypatch, capsys):
    bad = json.dumps(ANSWER | {"topic": "invalid-topic"})
    assert classify.decode_answer(bad, False) == {"status": "invalid", "truncated": False}
    test = classify.decode_answer(bad, False, diagnostic=True)
    assert test["error"] == "invalid label for topic" and test["preview"] == bad

    class Device:
        def __init__(self, name):
            self.name = name

        def classify(self, docs, *, diagnostic):
            assert diagnostic
            return [test for _ in docs]

    monkeypatch.setattr(classify, "load_models", lambda: [Device("cuda:0"), Device("cuda:1")])
    monkeypatch.setattr("sys.argv", ["classify", "check"])
    monkeypatch.setattr(classify.os, "umask", lambda mode: None)
    with pytest.raises(SystemExit, match="1"):
        classify.main()
    output = capsys.readouterr()
    assert "cuda:0" in output.out and "cuda:1" in output.out


def test_qwen_placement():
    from types import SimpleNamespace

    config = SimpleNamespace(num_hidden_layers=28, tie_word_embeddings=False)
    mapping = classify.layer_map(config, "cuda:0", "cuda:1")
    assert mapping["model.embed_tokens"] == mapping["model.layers.13"] == "cuda:0"
    assert mapping["model.layers.14"] == mapping["model.layers.27"] == mapping["lm_head"] == "cuda:1"


def test_numerical_failure_not_reported_as_bad_json():
    torch = pytest.importorskip("torch")
    guard = classify.FiniteScores()
    guard(None, torch.tensor([[0.0, float("-inf")]]))
    guard.check()
    for value in (float("nan"), float("inf"), float("-inf")):
        guard = classify.FiniteScores()
        guard(None, torch.tensor([[1.0, 2.0], [value, value]]))
        guard(None, torch.tensor([[1.0, 2.0]]))
        with pytest.raises(RuntimeError, match="non-finite"):
            guard.check()


def test_independent_replicas(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: ((31 if i != 1 else 20) * 2**30, 32 * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "test")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: 0)
    monkeypatch.setattr(classify, "Classifier", lambda device: device)
    assert classify.load_models() == ["cuda:0", "cuda:2"]
    guard = classify.FiniteScores()
    guard(None, torch.zeros(1, 32))
    with pytest.raises(RuntimeError, match="constant"):
        guard.check()
