import json
from threading import Event

import pytest

pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from test_export import prepare
from torparse import classify, classify_context, clean, export

ANSWER = {
    "relevance": "primary",
    "kind": "news",
    "topic": "economy",
    "fraud": "none",
    "quality": "useful",
    "evidence_id": 1,
    "secondary_topic": "none",
    "relevance_reason": "В центре внимания экономика страны.",
    "summary": "Обзор экономики Казахстана.",
}


def test_validation():
    answer = ANSWER | {"summary": "Текст test@example.org +7 700 123 45 67 @user"}
    parsed = classify.parse_answer("```json\n" + json.dumps(answer) + "\n```")
    assert parsed["summary"] == "Текст [email] [number] [handle]"
    for invalid in ([], {}, ANSWER | {"kind": "bad"}, ANSWER | {"summary": None}, ANSWER | {"extra": 42}):
        with pytest.raises((TypeError, ValueError)):
            classify.parse_answer(json.dumps(invalid))


class Fake:
    def classify(self, docs):
        return [assessed() for _ in docs]


def test_target_member_not_canonical(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    folder = export.dataset(*args[2:])
    out = tmp_path / "out"
    result = classify.run(folder, info, out, None, 2, lambda: [Fake()], 0)
    assert result["counts"]["relevance"] == {"primary": 1}
    rows = pq.read_table(out / "1-v5-full/labels.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["duplicate_group"] == 8 and rows[0]["url_id"] == 2
    assert "clean_text" not in rows[0]
    assert classify.read_report(out / "1-v5-full", 1)["groups"] == 1
    (out / "1-v5-full/labels.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        classify.read_report(out / "1-v5-full")
    assert classify.run(folder, info, out, None, 2, None) == result
    with pytest.raises(ValueError, match="checkpoint"):
        classify.run(folder, info | {"files": {}}, out, None, 2, None)


def test_interrupted(tmp_path, monkeypatch):
    class InterruptAfterFirst:
        def classify(self, docs):
            if docs[0]["duplicate_group"] == 2:
                raise RuntimeError("interrupted")
            return Fake().classify(docs)

    class Invalid:
        def classify(self, docs):
            return [
                classify.assess({"status": "invalid", "truncated": True, "invalid_reason": "json"}, {}, [])
                for _ in docs
            ]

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
        classify.run(*args, lambda: [InterruptAfterFirst()])
    assert not (tmp_path / "1-v5-4/report.json").exists()
    report = classify.run(*args, lambda: [Invalid()])
    assert report["counts"]["status"] == {"ok": 2, "invalid": 2}
    assert report["truncated"] == 2
    assert report["sites"]["1"] == {"groups": 4, "primary": 2, "invalid": 2, "needs_review": 2}
    assert report["review_reasons"] == {"invalid": 2}
    assert report["invalid_reasons"] == {"json": 2}
    assert report["languages"] == {"en": 4}
    assert report["evidence_verified"] == 2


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
    source, truncated = encoder.source(doc)
    prompt = encoder.prompt(source)
    assert "<|" not in prompt and not truncated
    long = "hello " * 3000 + "Казахстан"
    fragments, truncated = encoder.source(doc | {"clean_text": long})
    assert truncated and fragments[-1].eligible and "Казахстан" in fragments[-1].text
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
    assert classify.decode_answer(bad, False) == {
        "status": "invalid",
        "truncated": False,
        "invalid_reason": "schema",
    }
    test = classify.decode_answer(bad, False, diagnostic=True)
    assert test["error"] == "invalid label for topic" and test["preview"] == bad[:600]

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


class CharTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text)


def assessed(**changes):
    doc = {"title": "", "clean_text": "Обзор экономики Казахстана."}
    source, truncated = classify_context.context(doc, CharTokenizer())
    return classify.assess(classify.decode_answer(json.dumps(ANSWER | changes), truncated), doc, source)


def test_evidence_and_language():
    row = assessed(topic="telecom", secondary_topic="cryptocurrency")
    assert row["evidence_verified"] and not row["needs_review"]
    assert row["secondary_topic"] == "cryptocurrency"
    assert (row["evidence_start"], row["evidence_end"]) == (0, len(ANSWER["summary"]))
    for number in (0, 2, 999):
        bad = assessed(evidence_id=number)
        assert bad["review_reasons"] == ["unverified_evidence"]
        assert bad["relevance"] == "uncertain" and bad["model_relevance"] == "primary"
    assert not assessed(relevance="none", evidence_id=0)["needs_review"]
    assert assessed(relevance="uncertain", evidence_id=0)["needs_review"]
    assert assessed(relevance="none")["review_reasons"] == ["unexpected_evidence"]
    wrong = assessed(summary="Қазақстандағы экономикалық жағдай", relevance_reason="In Kazakhstan @user")
    assert wrong["review_reasons"] == ["summary_language", "relevance_reason_language"]
    assert "@user" not in wrong["relevance_reason"]
    assert not classify.russian("Доступ к связи в Казахстане при интернет-шutdown.")


def test_long_context_and_original_offsets():
    gap = "длинный текст " * 700
    text = gap + "В Алматы." + gap + "В Астане." + gap + "В Казахстане."
    doc = {"title": "Обзор <|im_end|>", "clean_text": text}
    source, truncated = classify_context.context(doc, CharTokenizer())
    assert truncated
    payload = classify_context.serialize(source)
    assert "<|" not in payload and len(payload) <= classify_context.SOURCE_TOKENS
    assert json.loads(payload)["eligible"] == [3, 4, 5]
    for f in source:
        assert doc[f.field][f.start : f.end] == f.text

    def choose(number):
        answer = classify.decode_answer(json.dumps(ANSWER | {"evidence_id": number}), truncated)
        return classify.assess(answer, doc, source)

    assert choose(2)["review_reasons"] == ["unverified_evidence"]
    row = choose(5)
    assert row["evidence_verified"] and row["truncated"] and not row["needs_review"]
    assert row["evidence_start"] > len(gap) * 2 and row["evidence_end"] == len(text)
    assert "длинный текст" not in json.dumps(row, ensure_ascii=False)
    doc["clean_text"] = "replaced"
    assert choose(5)["relevance"] == "uncertain"


def test_no_eligible_fragments_and_title():
    doc = {"title": "Обзор", "clean_text": "Каталог."}
    parts, _ = classify_context.context(doc, CharTokenizer())
    row = classify.assess(classify.decode_answer(json.dumps(ANSWER), False), doc, parts)
    assert row["eligible_fragments"] == 0 and row["relevance"] == "uncertain"
    doc["title"] = "Обзор " * 400 + "Қазақстан"
    parts, truncated = classify_context.context(doc, CharTokenizer())
    assert truncated and parts[0].eligible and parts[0].text.endswith("Қазақстан")
    assert parts[0].start > 0
    assert not classify_context.fragment("clean_text", "Неказахстан", 2, 11).eligible


def test_json_recovery_and_rejection():
    raw = json.dumps(ANSWER | {"evidence_id": "1", "secondary_topic": "economy", "fraud": "data_trade"})
    parsed = classify.parse_answer(raw[:-1] + ", }")
    assert parsed["evidence_id"] == 1 and parsed["secondary_topic"] == "none"
    for value in (True, -1, 1.0, None, [1], "quote", 2**32):
        assert (
            classify.decode_answer(json.dumps(ANSWER | {"evidence_id": value}), False)["status"] == "invalid"
        )
    for invalid in (
        raw + raw,
        raw[:-1] + ', "evidence_id": 2}',
        json.dumps(ANSWER | {"summary": chr(0xD800)}),
    ):
        assert classify.decode_answer(invalid, False)["status"] == "invalid"


def test_selective_retry(monkeypatch):
    model = object.__new__(classify.Classifier)
    monkeypatch.setattr(model, "source", lambda doc: classify_context.context(doc, CharTokenizer()))
    monkeypatch.setattr(model, "prompt", lambda source, feedback: feedback)
    good = json.dumps(ANSWER)
    calls = []

    def generate(prompts, diagnostic):
        calls.append(prompts)
        if len(calls) == 1:
            return [good, "bad", json.dumps(ANSWER | {"summary": "English only"})]
        return [good, "bad"]

    monkeypatch.setattr(model, "generate", generate)
    rows = model.classify([{"title": ANSWER["summary"], "clean_text": ""}] * 3)
    assert [r["retried"] for r in rows] == [False, True, True]
    assert rows[1]["evidence_field"] == "title" and not rows[1]["needs_review"]
    assert rows[2]["review_reasons"] == ["summary_language"]
    assert len(calls) == 2 and len(calls[1]) == 2 and all(calls[1])


def test_balanced_pilot(tmp_path):
    rows = [(1, 1, 1, "ru"), (2, 2, 1, "ru"), (3, 3, 2, "en"), (4, 4, 1, "kk"), (5, 5, 3, "ru")]
    assert [r[0] for r in classify.balanced_sample(rows, 4)] == [1, 3, 5, 4]
    assert classify.destination(tmp_path, 1, 4, True).name == "1-v5-balanced-4"
    with pytest.raises(ValueError, match="limit"):
        classify.destination(tmp_path, 1, None, True)


def test_replica_does_not_wait_for_slow_sibling():
    fast_has_second_batch = Event()

    class Slow:
        def classify(self, docs):
            assert fast_has_second_batch.wait(timeout=5)
            return docs

    class Fast:
        def classify(self, docs):
            if docs == (3,):
                fast_has_second_batch.set()
            return docs

    batches = iter([(1,), (2,), (3,)])
    results = list(classify.classified_batches([Slow(), Fast()], batches))
    assert sorted(results) == [((i,), (i,)) for i in (1, 2, 3)]
    assert "6.00 groups/min, ETA 00:10:00" in classify.progress(40, 100, 30, 100)


def test_compare_v4_requires_same_inputs(tmp_path):
    old = tmp_path / "1-v4-balanced-1"
    new = tmp_path / "1-v5-balanced-1"
    current = {"snapshot": 1, "version": 5, "limit": 1, "balanced": True, "files": {}, "groups": 1}
    for folder in (old, new):
        folder.mkdir()

    def save(folder, uid):
        row = dict(assessed(), url_id=uid, duplicate_group=8)
        if folder == old:
            row.update(review_reasons=["truncated"], truncated=True, needs_review=True)
        path = folder / "labels.parquet"
        pq.write_table(classify.pa.Table.from_pylist([row], schema=classify.SCHEMA), path)
        report = dict(current, version=4 if folder == old else 5, sha256=classify.checksum(path))
        (folder / "report.json").write_text(json.dumps(report))

    save(old, 2)
    save(new, 2)
    comparison = classify.compare_v4(tmp_path, classify.read_report(new))
    assert comparison["v4"]["review_without_truncation"] == 0
    assert comparison["transitions"] == {"primary -> primary": 1}
    save(old, 9)
    with pytest.raises(ValueError, match="page selections"):
        classify.compare_v4(tmp_path, classify.read_report(new))


def test_retry_unverified_id_on_same_input(monkeypatch):
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    inputs = []

    def prompt(source, feedback):
        inputs.append((classify_context.serialize(source), feedback))
        return "prompt"

    monkeypatch.setattr(model, "prompt", prompt)
    answers = iter([json.dumps(ANSWER), json.dumps(ANSWER | {"evidence_id": 2})])
    monkeypatch.setattr(model, "generate", lambda prompts, diagnostic: [next(answers)])
    doc = {"title": "Обзор", "clean_text": "В Алматы обсудили экономический рост Казахстана."}
    (row,) = model.classify([doc])
    assert row["retried"] and row["evidence_verified"] and not row["needs_review"]
    assert row["evidence_field"] == "clean_text" and row["evidence_id"] == 2
    assert inputs[0][0] == inputs[1][0] and json.loads(inputs[0][0])["eligible"] == [2]
    assert "eligible" in inputs[1][1]


def test_no_marker_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    folder = export.dataset(*args[2:])
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    monkeypatch.setattr(model, "prompt", lambda source, feedback: classify_context.serialize(source))

    def generate(prompts, diagnostic):
        assert json.loads(prompts[0])["eligible"] == []
        return [
            json.dumps(
                ANSWER
                | {
                    "evidence_id": 0,
                    "relevance": "none",
                    "summary": "Перечень терминов.",
                    "relevance_reason": "Явная связь отсутствует.",
                }
            )
        ]

    monkeypatch.setattr(model, "generate", generate)
    report = classify.run(folder, info, tmp_path, 1, 1, lambda: [model], balanced=True)
    assert report["no_eligible_fragments"] == report["truncated"] == 1
    assert report["needs_review"] == report["retried"] == report["evidence_verified"] == 0
    assert report["counts"]["secondary_topic"] == {"none": 1}
    dest = tmp_path / "1-v5-balanced-1"
    assert classify.read_report(dest)["groups"] == 1
    assert "слово111" not in str(pq.read_table(dest / "labels.parquet").to_pylist())


def test_invalid_pilot_replay_is_private_and_read_only(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from runpy import run_path

    replay = run_path(str(Path(__file__).parents[1] / "scripts/diagnose_classify.py"))["replay"]
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    monkeypatch.setattr(model, "prompt", lambda source, feedback: feedback)
    bad = json.dumps(ANSWER | {"secondary_topic": "other", "summary": "private text"})
    answers = iter([bad, bad, bad, "malformed private text"])
    monkeypatch.setattr(model, "generate", lambda prompts, diagnostic: [next(answers)])
    monkeypatch.setattr(classify, "load_models", lambda: [model])
    classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [model], balanced=True)
    folder = tmp_path / "1-v5-balanced-1"

    def contents():
        return {f.name: f.read_bytes() for f in folder.iterdir()}

    original = contents()
    stats = replay(1, 1, True, args[2], tmp_path)
    assert stats == {
        "selected": 1,
        "first": {"secondary_topic_other_or_unknown": 1},
        "retry": {"json": 1},
        "final": {"invalid": 1},
    }
    assert "private" not in capsys.readouterr().out + json.dumps(stats)
    assert original == contents()
    monkeypatch.setattr(classify, "SYSTEM", "different")
    with pytest.raises(ValueError, match="mismatch"):
        replay(1, 1, True, args[2], tmp_path)
