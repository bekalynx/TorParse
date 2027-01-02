import json
from threading import Event

import pytest

pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from test_export import prepare
from torparse import classify, classify_audit, classify_context, clean, export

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
    rows = pq.read_table(out / "1-v9-full/labels.parquet").to_pylist()
    assert len(rows) == 1
    assert rows[0]["duplicate_group"] == 8 and rows[0]["url_id"] == 2
    assert "clean_text" not in rows[0]
    assert classify.read_report(out / "1-v9-full", 1)["groups"] == 1
    (out / "1-v9-full/labels.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        classify.read_report(out / "1-v9-full")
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
    from types import SimpleNamespace

    ticks = iter([0, 5, 5, 500, 510, 510])
    monkeypatch.setattr(classify, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    with pytest.raises(RuntimeError, match="interrupted"):
        classify.run(*args, lambda: [InterruptAfterFirst()])
    assert not (tmp_path / "1-v9-4/report.json").exists()
    report = classify.run(*args, lambda: [Invalid()])
    assert report["processing_seconds"] == 15 and report["groups_per_minute"] == 16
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
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + alphabet)}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", eos_token="[SEP]")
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
    inputs = encoder.tok("hello world " * 52, return_tensors="pt")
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
        "invalid_reason": "topic",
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

    def generate(prompts, diagnostic, candidates):
        calls.append(prompts)
        if len(calls) == 1:
            return [good, "bad", json.dumps(ANSWER | {"summary": "English only"})]
        assert candidates[0].prefill == ""
        assert candidates[1].prefill.endswith(classify.PROSE)
        return [good, "bad"]

    monkeypatch.setattr(model, "generate", generate)
    rows = model.classify([{"title": ANSWER["summary"], "clean_text": ""}] * 3)
    assert [r["retried"] for r in rows] == [False, True, True]
    assert [r["retry_reasons"] for r in rows] == [[], ["invalid"], ["summary_language"]]
    assert [r["retry_improved"] for r in rows] == [False, True, False]
    assert [r["prose_retried"] for r in rows] == [False, False, True]
    assert rows[1]["evidence_field"] == "title" and not rows[1]["needs_review"]
    assert rows[2]["review_reasons"] == ["summary_language"]
    assert len(calls) == 2 and len(calls[1]) == 2 and all(calls[1])


def test_balanced_pilot(tmp_path):
    rows = [(1, 1, 1, "ru"), (2, 2, 1, "ru"), (3, 3, 2, "en"), (4, 4, 1, "kk"), (5, 5, 3, "ru")]
    assert [r[0] for r in classify.balanced_sample(rows, 4)] == [1, 3, 5, 4]
    assert classify.destination(tmp_path, 1, 4, True).name == "1-v9-balanced-4"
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


@pytest.mark.parametrize("baseline", [4, 5, 6, 7, 8])
def test_compare_requires_same_inputs(tmp_path, baseline):
    old = tmp_path / f"1-v{baseline}-balanced-1"
    new = tmp_path / "1-v9-balanced-1"
    current = {"snapshot": 1, "version": 9, "limit": 1, "balanced": True, "files": {}, "groups": 1}
    for folder in (old, new):
        folder.mkdir()

    def save(folder, uid):
        row = dict(assessed(), url_id=uid, duplicate_group=8)
        if folder == old:
            row.update(review_reasons=["truncated"], truncated=True, needs_review=True)
        path = folder / "labels.parquet"
        pq.write_table(classify.pa.Table.from_pylist([row], schema=classify.SCHEMA), path)
        report = dict(current, version=baseline if folder == old else 9, sha256=classify.checksum(path))
        (folder / "report.json").write_text(json.dumps(report))

    save(old, 2)
    save(new, 2)
    comparison = classify.compare(tmp_path, classify.read_report(new), baseline)
    assert comparison[f"v{baseline}"]["review_without_truncation"] == 0
    assert comparison["transitions"] == {"primary -> primary": 1}
    save(old, 9)
    with pytest.raises(ValueError, match="page selections"):
        classify.compare(tmp_path, classify.read_report(new), baseline)


def test_retry_unverified_id_on_same_input(monkeypatch):
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    inputs = []

    def prompt(source, feedback):
        inputs.append((classify_context.serialize(source), feedback))
        return "prompt"

    monkeypatch.setattr(model, "prompt", prompt)
    answers = iter([json.dumps(ANSWER), json.dumps(ANSWER | {"evidence_id": 2})])
    monkeypatch.setattr(model, "generate", lambda prompts, diagnostic, candidates: [next(answers)])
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

    def generate(prompts, diagnostic, candidates):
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
    dest = tmp_path / "1-v9-balanced-1"
    assert classify.read_report(dest)["groups"] == 1
    assert "слово111" not in str(pq.read_table(dest / "labels.parquet").to_pylist())


@pytest.mark.parametrize("baseline", [5, 6, 7, 8])
def test_invalid_pilot_replay_is_private_and_read_only(tmp_path, monkeypatch, capsys, baseline):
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
    answers = iter(["bad", "bad", bad, "malformed private text", bad, bad])
    monkeypatch.setattr(model, "generate", lambda prompts, diagnostic, candidates: [next(answers)])
    monkeypatch.setattr(classify, "load_models", lambda: [model])
    classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [model], balanced=True)
    folder = tmp_path / "1-v9-balanced-1"

    def contents():
        return {f.name: f.read_bytes() for f in folder.iterdir()}

    original = contents()
    stats = replay(1, 1, True, args[2], tmp_path)
    assert stats == {
        "source_version": 9,
        "classifier_version": 9,
        "selected": 1,
        "first": {"invalid label for secondary_topic": 1},
        "retry": {"json": 1},
        "final": {"partial": 1},
    }
    assert "private" not in capsys.readouterr().out + json.dumps(stats)
    assert original == contents()
    old = tmp_path / f"1-v{baseline}-balanced-1"
    old.mkdir()
    (old / "labels.parquet").write_bytes(original["labels.parquet"])
    (old / "report.json").write_text(
        json.dumps(dict(json.loads(original["report.json"]), version=baseline, prompt_sha256="old"))
    )
    previous = replay(1, 1, True, args[2], tmp_path, **{f"from_v{baseline}": True})
    assert previous["source_version"] == baseline and previous["final"] == {"partial": 1}
    monkeypatch.setattr(classify, "SYSTEM", "different")
    with pytest.raises(ValueError, match="mismatch"):
        replay(1, 1, True, args[2], tmp_path)


@pytest.mark.parametrize("value", ["out_of_vocab", ["finance", "law"], "other", None, 2])
def test_partial_topic_is_never_a_valid_none(value):
    row = assessed(secondary_topic=value)
    assert row["status"] == "partial" and row["secondary_topic"] is None
    assert row["review_reasons"] == ["invalid_secondary_topic"] and row["needs_review"]
    assert row["topic"] == "economy" and row["evidence_verified"]
    assert "out_of_vocab" not in json.dumps(row)
    assert classify.response_rank(row) < classify.response_rank(assessed(topic="bad"))
    assert classify.response_rank(assessed()) < classify.response_rank(row)
    assert classify.response_rank(row) < classify.response_rank(assessed(evidence_id=0))


@pytest.mark.parametrize("field", ["topic", "fraud", "secondary_topic", "evidence_id"])
def test_correct_specific_field_without_echoing_invalid_input(field, monkeypatch):
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    prompts = []
    monkeypatch.setattr(model, "prompt", lambda source, feedback: feedback)
    answers = iter([json.dumps(ANSWER | {field: "private and invalid"}), json.dumps(ANSWER)])

    def generate(batch, diagnostic, candidates):
        prompts.extend(batch)
        return [next(answers)]

    monkeypatch.setattr(model, "generate", generate)
    (row,) = model.classify([{"title": "", "clean_text": ANSWER["summary"]}])
    assert row["retried"] and row["status"] == "ok" and not row["needs_review"]
    assert field in prompts[1] and "private" not in prompts[1]
    if field in classify.LABELS:
        assert all(value in prompts[1] for value in classify.LABELS[field])


def test_partial_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)

    class Partial:
        def classify(self, docs):
            return [assessed(secondary_topic="bad") for _ in docs]

    report = classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [Partial()])
    assert report["counts"]["status"] == {"partial": 1}
    assert report["counts"]["secondary_topic"] == {} and report["counts"]["topic"] == {"economy": 1}
    assert report["review_reasons"] == {"invalid_secondary_topic": 1}
    assert pq.read_table(tmp_path / "1-v9-1/labels.parquet")["secondary_topic"].null_count == 1


def test_compact_answer():
    values = [
        "primary",
        1,
        "news",
        "economy",
        "none",
        "none",
        "useful",
        ANSWER["summary"],
        ANSWER["relevance_reason"],
    ]
    assert classify.parse_answer(json.dumps(values)) == ANSWER
    for invalid in (values[1:], values + ["extra"], values[:1] + [True] + values[2:]):
        assert classify.decode_answer(json.dumps(invalid), False)["status"] == "invalid"


def test_constrained_batch_with_different_evidence_choices():
    torch = pytest.importorskip("torch")

    class Ascii:
        def encode(self, text, **_):
            return list(text.encode())

        def decode(self, tokens, **_):
            return bytes(tokens).decode()

    choices = classify.Choices(Ascii(), classify.LABELS)
    processor = classify.PrefixFilter(choices, [classify.Evidence((1, 3)), classify.Evidence(())])
    long = '["related",3,"directory","cryptocurrency","law","payment","technical"]' + classify.PROSE
    short = '["none",0,"ad","trade","none","job","spam"]' + classify.PROSE
    long, short = long.encode(), short.encode()
    ids = torch.zeros(2, 1, dtype=torch.long)
    for i in range(len(long) + 2):
        scores = torch.arange(256, dtype=torch.float32).repeat(2, 1)
        logits = processor(ids, scores)
        if i == 2:
            assert torch.isfinite(logits[0, ord("r")])
            assert set(torch.isfinite(logits[1]).nonzero().flatten().tolist()) == {ord("n"), ord("u")}
        if i == len('["related",'):
            assert set(torch.isfinite(logits[0]).nonzero().flatten().tolist()) == {ord("1"), ord("3")}
        if i == len('["none",'):
            assert torch.isfinite(logits[1]).sum() == 1
        for j, text in enumerate((long, short)):
            if i < len(text):
                token = text[i]
                assert logits[j, token] == token
                ids[j, 0] = token
            else:
                assert torch.isfinite(logits[j]).all()
    assert processor.finished


def test_missing_candidates_cannot_be_repaired_by_retry(monkeypatch):
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    monkeypatch.setattr(model, "prompt", lambda source, feedback: "")
    calls = []

    def generate(prompts, diagnostic, candidates):
        calls.append(candidates)
        return [json.dumps(ANSWER)]

    monkeypatch.setattr(model, "generate", generate)
    (row,) = model.classify([{"title": "Gardening", "clean_text": "Spring planting."}])
    assert calls == [[classify.Evidence(())]]
    assert row["relevance"] == "uncertain" and not row["retried"]
    assert row["review_reasons"] == ["unverified_evidence"]


def test_audit_evidence_and_redaction():
    base = {
        "eligible_fragments": 1,
        "review_reasons": ["unverified_evidence"],
        "evidence_id": 0,
        "model_relevance": "related",
    }
    stats = classify_audit.evidence_stats(
        [
            base,
            base | {"eligible_fragments": 0},
            base | {"evidence_id": 3},
            base | {"eligible_fragments": 0, "review_reasons": ["invalid"], "model_relevance": None},
        ]
    )
    assert stats["unverified_evidence"] == {
        "no_candidate": 1,
        "zero_with_candidates": 1,
        "rejected_nonzero_id": 1,
    }
    assert stats["no_candidates_by_prediction"] == {"invalid": 1, "related": 1}
    text = classify_audit.review_text(
        {
            "title": "\x1b[31m\u202eКазахстан",
            "clean_text": "private.onion example@test.org @handle +77777777777",
        }
    )
    assert "Казахстан" in text
    assert all(s not in text for s in ("\x1b", "\u202e", "private", "@", "777"))


def test_blind_review_shared_between_versions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    report = classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [Fake()], balanced=True)
    dest = tmp_path / "1-v9-balanced-1"
    old = tmp_path / "1-v6-balanced-1"
    old.mkdir()
    labels = pq.read_table(dest / "labels.parquet").drop(["retry_improved", "retry_reasons"])
    pq.write_table(labels, old / "labels.parquet")
    previous = report | {"version": 6, "sha256": classify.checksum(old / "labels.parquet")}
    (old / "report.json").write_text(json.dumps(previous))
    assert classify_audit.audit(old, previous, 0)["manual"]["reviewed"] == 0
    assert not list(tmp_path.glob("review-*"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    with pytest.raises(ValueError, match="terminal"):
        classify_audit.audit(old, previous, 1, args[2])
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    answers = iter(["q", "?", "m"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert classify_audit.audit(old, previous, 1, args[2])["manual"]["reviewed"] == 0
    scores = classify_audit.audit(old, previous, 1, args[2])["manual"]
    assert scores["manual_to_model"] == {"mention -> primary": 1}
    assert scores["agreement_pct"] == 0
    assert "primary" not in capsys.readouterr().out
    assert classify_audit.audit(dest, report, 1, args[2])["manual"] == scores
    assert classify_audit.audit(dest, report, 0)["manual"] == scores
    with pytest.raises(ValueError, match="dataset mismatch"):
        classify_audit.audit(dest, report | {"files": {}}, 1, args[2])
    assert classify.read_report(old) == previous


@pytest.mark.parametrize(
    "name",
    [
        "Ղազախստան",
        "Cazaquistão",
        "Қазақстан",
        "Казахстане",
        "哈薩克斯坦",
        "قزاقستان",
        "Уральске",
        "Kazachstan",
    ],
)
def test_v8_geography_in_source(name):
    title = "Обзор " + name
    doc = {"title": title, "clean_text": ""}
    source, truncated = classify_context.context(doc, CharTokenizer())
    assert not truncated and source[0].eligible and not source[0].mention_only
    row = classify.assess(classify.decode_answer(json.dumps(ANSWER), False), doc, source)
    assert row["evidence_verified"] and title[row["evidence_start"] : row["evidence_end"]] == title


@pytest.mark.parametrize(
    "text",
    [
        "Уральские пельмени",
        "Газета Уральский рабочий",
        "task-kazakh-kde-desktop",
        "Қазақ тілі English Français Deutsch",
        "Langue Français Kazakh English",
        "Қазақша (KK Kazakh)",
    ],
)
def test_v8_localization_is_not_geography(text):
    assert not classify_context.positions(text)
    assert not classify_context.fragment("title", text, 0, len(text)).eligible
    # An unrelated language selector cannot suppress a local story.
    mixed = text + " В Алматы открылась выставка."
    assert classify_context.positions(mixed) == [mixed.index("Алматы")]


@pytest.mark.parametrize(
    "listing",
    [
        "Россия, Украина и Казахстан",
        "Kazakhstan, Uzbekistan, Kyrgyzstan",
        "Эстония Қазақстан Қырғызстан Өзбекстан",
        "bitcoin ethereum " * 6 + "Казахстан",
    ],
)
def test_v8_weak_evidence_only_supports_mention(listing):
    doc = {"title": listing, "clean_text": "В Алматы открылась выставка."}
    source, _ = classify_context.context(doc, CharTokenizer())
    plan = classify.generation_plan(source, None)
    assert plan.eligible == (1, 2) and plan.mention_only == (1,)
    assert json.loads(classify_context.serialize(source))["mention_only"] == [1]
    for label, number, verified in [("primary", 1, False), ("mention", 1, True), ("related", 2, True)]:
        response = classify.decode_answer(
            json.dumps(ANSWER | {"relevance": label, "evidence_id": number}), False
        )
        row = classify.assess(response, doc, source)
        assert row["evidence_verified"] is verified
        if not verified:
            assert row["relevance"] == "uncertain"


def test_v8_substantive_cue_after_lists():
    text = "Россия, Украина и Казахстан подписали соглашение."
    assert not classify_context.fragment("clean_text", text, 0, len(text)).mention_only
    lists = ("Тарифы: Казахстан, Россия, Украина. " + "пробел " * 90) * 6
    news = "Саммит в Алматы."
    text = lists + news + lists
    fragments, _ = classify_context.context({"title": "", "clean_text": text}, CharTokenizer())
    assert any("Алматы" in f.text and not f.mention_only for f in fragments)


def test_v8_constrained_options_and_prose_retry():
    class Bytes:
        def encode(self, text, **_):
            return list(text.encode())

        def decode(self, tokens, **_):
            return bytes(tokens).decode()

    choices = classify.Choices(Bytes(), classify.LABELS)

    def allowed(root, prefix):
        for token in prefix.encode():
            if token not in root:
                return False
            root = root[token]
        return True

    root = choices.start((1, 2), (1,))
    assert not allowed(root, '["primary",1,') and not allowed(root, '["related",1,')
    assert allowed(root, '["primary",2,') and allowed(root, '["mention",1,')
    weak = choices.start((1,), (1,))
    assert not allowed(weak, '["primary"')
    assert allowed(weak, '["none",0,') and allowed(weak, '["uncertain",0,')
    previous = assessed(summary="English only")
    source, _ = classify_context.context({"title": "Алматы", "clean_text": ""}, CharTokenizer())
    plan = classify.generation_plan(source, previous)
    assert plan.prefill.endswith(classify.PROSE)
    assert classify.PrefixFilter(choices, [plan]).nodes == [{}]
    parsed = classify.parse_answer(
        plan.prefill + 'Статья "Обзор" о Казахстане.\nСвязь: Главная тема — экономика Казахстана.'
    )
    assert all(parsed[k] == ANSWER[k] for k in classify.ORDER[:-2])
    for suffix in ["", "Обзор.", "Обзор.\nСвязь:", "Итог\nСвязь: нет\nлишнее", "Итог\nСвязь: нет\nСвязь: да"]:
        assert classify.decode_answer(plan.prefill + suffix, False)["status"] == "invalid"


def test_v8_holdout_does_not_overlap():
    selected = [(n, n + 9) for n in range(1000)]
    original = classify_audit.review_sample(selected, 50)
    holdout = classify_audit.review_sample(selected[::-1], 50, 50)
    assert len(holdout) == 50 and not set(holdout).intersection(original)
    assert original + holdout == classify_audit.review_sample(selected, 100)
    with pytest.raises(ValueError):
        classify_audit.review_sample(selected, 50, -1)


def test_private_holdout(tmp_path, monkeypatch):
    from pathlib import Path
    from runpy import run_path

    sample = run_path(str(Path(__file__).parents[1] / "scripts/review_sample.py"))["sample"]
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    report = classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [Fake()], balanced=True)
    dest = tmp_path / "1-v9-balanced-1"
    old = tmp_path / "1-v8-balanced-1"
    old.mkdir()
    (old / "labels.parquet").write_bytes((dest / "labels.parquet").read_bytes())
    (old / "report.json").write_text(json.dumps(report | {"version": 8}))
    result = sample(args[2], tmp_path, 1, 1, 0, 1)
    assert set(result["blind"][0]) == {"n", "text"}
    assert result["predictions"] == [{"n": 1, "v8": "primary", "v9": "primary"}]
    summary = result["summary"]
    assert summary["comparison"]["transitions"] == {"primary -> primary": 1}
    assert summary["v8"]["groups"] == summary["v9"]["groups"] == 1
    assert "country_title_labels" in summary["v9"]
    assert "sites" not in summary["v9"] and "url_id" not in json.dumps(summary)
    assert not list(tmp_path.glob("review-*.sqlite3"))
    with pytest.raises(ValueError, match="incomplete"):
        sample(args[2], tmp_path, 1, 1, 1, 1)
    (old / "labels.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        sample(args[2], tmp_path, 1, 1, 0, 1)


def test_v8_prose_retry_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    monkeypatch.setattr(model, "prompt", lambda source, feedback: "")
    calls = []

    def generate(prompts, diagnostic, candidates):
        calls.append(candidates[0])
        if len(calls) == 1:
            return [json.dumps(ANSWER | {"summary": "English only", "relevance": "none", "evidence_id": 0})]
        return [calls[-1].prefill + 'Обзор "новых" технологий.\nСвязь: Страна не упоминается.']

    monkeypatch.setattr(model, "generate", generate)
    report = classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [model])
    assert report["retried"] == report["retry_improved"] == report["prose_retried"] == 1
    assert report["only_weak_fragments"] == 0
    assert report["counts"]["relevance"] == {"none": 1}
    assert report["counts"]["status"] == {"ok": 1}
    row = pq.read_table(tmp_path / "1-v9-1/labels.parquet").to_pylist()[0]
    assert row["prose_retried"] and row["evidence_id"] == 0
    assert row["summary"] == 'Обзор "новых" технологий.'


@pytest.mark.parametrize(
    "text",
    [
        "Updated translations for Kazakh.",
        "Add kazakh-desktop task. Localises the desktop in Kazakh.",
        "Package: task-kazakh. Kazakh environment. Documentation in Kazakh to help Kazakh speaking people use Debian.",
        "Latviešu Eesti Català Беларуская Қазақ тілі Oʻzbekcha Türkmençe Azərbaycanca Kurdî",
        "Select language: Kazakh",
    ],
)
def test_v9_language_without_country(text):
    assert classify_context.positions(text) == []
    combined = text + " A festival in Kazakhstan opens today."
    assert classify_context.positions(combined) == [combined.index("Kazakhstan")]


@pytest.mark.parametrize(
    "text",
    [
        "Покрытие (РФ, Казахстан, Украина и СНГ).",
        "Россия (Почта) Казахстан (Почта) Украина (Почта)",
        "London, England - Almaty, Kazakhstan - Riga, Latvia",
        "Turkey Switzerland Kazakhstan Serbia Norway Iceland Brazil Japan",
        "Грузия (от 30$). Казахстан (цена от 20$). Армения (от 25$).",
        "bitcoin bitcoin алматы ethereum покупки",
    ],
)
def test_v9_list_vs_local_story(text):
    weak = classify_context.fragment("clean_text", text, 0, len(text))
    assert weak.eligible and weak.mention_only
    mixed = text + " В Астане открыли библиотеку."
    fragment = classify_context.fragment("clean_text", mixed, 0, len(mixed))
    assert fragment.eligible and not fragment.mention_only


@pytest.mark.parametrize(
    "text",
    [
        "Astana, Kazakhstan hosts an exhibition.",
        "Россия, Украина и Казахстан согласовали текст.",
        "Кыргызстан, Узбекистан, Казахстан, Грузия и Армения подписали договор.",
        "Казахстан принял бюджет. Билеты стоили 10$, 20$ и 30$.",
        "Kazakh athletes returned from the games.",
    ],
)
def test_v9_do_not_restrict_specific_events(text):
    item = classify_context.fragment("title", text, 0, len(text))
    assert item.eligible and not item.mention_only


def test_v9_clipped_country_is_not_evidence():
    text = "Travel in Kazakhstan"
    assert not classify_context.fragment("title", text, 0, len("Travel in Kazakh")).eligible
    assert classify_context.fragment("title", text, 0, len(text)).country_title


@pytest.mark.parametrize(
    "title",
    [
        "Gazagystan Archives - Türkmençe",
        "Қазақстан: жаңалықтар",
        "Прогноз погоды для Казахстана",
        "Travel in Kazakhstan | Daily",
        "Казахстан, КЗ, РК",
        "Ղազախստան Archives",
    ],
)
def test_v9_country_title_hint_preserves_alternatives(title):
    doc = {"title": title, "clean_text": "Home | About | Next"}
    fragments, _ = classify_context.context(doc, CharTokenizer())
    assert json.loads(classify_context.serialize(fragments))["country_title"] == 1
    row = classify.assess(
        classify.decode_answer(json.dumps(ANSWER | {"relevance": "none", "evidence_id": 0}), False),
        doc,
        fragments,
    )
    assert row["relevance"] == "none" and row["review_reasons"] == ["title_conflict"]
    assert not classify.generation_plan(fragments, row).prefill
    positive = classify.assess(classify.decode_answer(json.dumps(ANSWER), False), doc, fragments)
    assert positive["country_title"] and not positive["needs_review"]
    assert positive["evidence_verified"] and positive["evidence_field"] == "title"


@pytest.mark.parametrize(
    "title",
    [
        "Coverage in Kazakhstan, Russia and Ukraine",
        "Pricing | Kazakhstan",
        "Kazakh translation",
        "Список: Россия, Украина, Казахстан",
    ],
)
def test_v9_no_title_hint_on_menu_or_localization(title):
    source, _ = classify_context.context({"title": title, "clean_text": "Каталог."}, CharTokenizer())
    assert "country_title" not in json.loads(classify_context.serialize(source))


@pytest.mark.parametrize("corrected", [True, False])
def test_v9_recheck_title_once_and_publish(tmp_path, monkeypatch, corrected):
    monkeypatch.setattr(clean, "language", lambda text: "ru")
    args = prepare(tmp_path)
    info = export.run(*args)
    model = object.__new__(classify.Classifier)
    model.tok = CharTokenizer()
    doc = {
        "title": "Gazagystan Archives",
        "clean_text": "Menu",
        "duplicate_group": 8,
        "url_id": 2,
        "site_id": 2,
        "language": "tk",
    }
    monkeypatch.setattr(classify, "documents", lambda *_: iter([doc]))
    monkeypatch.setattr(model, "prompt", lambda source, feedback: feedback)
    negative = json.dumps(ANSWER | {"relevance": "none", "evidence_id": 0})
    answers = iter([negative, json.dumps(ANSWER) if corrected else negative])
    calls = []

    def generate(prompts, diagnostic, candidates):
        calls.append(prompts[0])
        assert candidates[0].eligible == (1,) and not candidates[0].prefill
        return [next(answers)]

    monkeypatch.setattr(model, "generate", generate)
    result = classify.run(export.dataset(*args[2:]), info, tmp_path, 1, 1, lambda: [model])
    assert len(calls) == 2 and "заголовок" in calls[1]
    assert result["country_title_labels"] == {("primary" if corrected else "none"): 1}
    assert result["retried"] == 1 and result["prose_retried"] == 0
    assert result["retry_reasons"] == {"title_conflict": 1}
    assert result["needs_review"] == int(not corrected)
    assert result["evidence_verified"] == int(corrected)


def test_v9_review_masking_and_holdout():
    from pathlib import Path
    from runpy import run_path

    script = run_path(str(Path(__file__).parents[1] / "scripts/review_sample.py"))
    rows = [(i, i + 10) for i in range(1000)]
    new = classify_audit.review_sample(rows, script["COUNT"], script["OFFSET"])
    assert len(new) == 50 and not set(new).intersection(classify_audit.review_sample(rows, 100))
    text = classify_audit.review_text(
        {
            "title": "Казахстан | Threema: TESTABCD",
            "clean_text": "PGP: ABCD 1234 5678 1234 5678 1234 5678 1234 Telegram: sample_test",
        }
    )
    assert "Казахстан" in text and "[id]" in text and text.count("[handle]") == 2
    assert all(s not in text for s in ("ABCD", "1234", "sample_test"))
