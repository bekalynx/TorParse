"""M9: resumable, offline dense retrieval over M8.5 nonempty representatives."""

import argparse
import fcntl
import heapq
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import export
from .snapshot import checksum, reserve

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d13f1b27baf31030b7fd040960d60d909913633f"
MODEL_DIR = Path("/model")
DIM = 768
WINDOW, OVERLAP, SHARD = 448, 64, 256
DTYPE = np.dtype(
    [
        ("group", "<i8"),
        ("site", "<i8"),
        ("row", "<i8"),
        ("start", "<i8"),
        ("end", "<i8"),
        ("vector", "<f2", DIM),
    ]
)


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["model.safetensors", "*.json", "sentencepiece.bpe.model"],
    )
    for name in ("model.safetensors", "tokenizer.json", "config.json"):
        if not (MODEL_DIR / name).is_file():
            raise RuntimeError(f"missing model artifact {name}")


class Encoder:
    def __init__(self, device, folder=MODEL_DIR):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
        self.model = (
            AutoModel.from_pretrained(
                folder,
                local_files_only=True,
                use_safetensors=True,
                dtype=torch.float16 if device.startswith("cuda") else torch.float32,
                attn_implementation="eager",
            )
            .to(device)
            .eval()
        )
        if not self.tokenizer.is_fast or self.model.config.hidden_size != DIM:
            raise ValueError("unexpected tokenizer or model dimensions")

    def windows(self, text):
        tok = self.tokenizer
        result = tok(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False
        )
        tokens, offsets = result["input_ids"], result["offset_mapping"]
        prefix = tok.encode("passage: ", add_special_tokens=False)
        if not tokens:
            raise ValueError("nonempty document produced no tokens")
        for i in range(0, len(tokens), WINDOW - OVERLAP):
            ids = tok.build_inputs_with_special_tokens(prefix + tokens[i : i + WINDOW])
            yield ids, offsets[i][0], offsets[min(i + WINDOW, len(tokens)) - 1][1]
            if i + WINDOW >= len(tokens):
                break

    def encode(self, sequences):
        import torch

        padded = self.tokenizer.pad({"input_ids": sequences}, padding=True, return_tensors="pt")
        ids, mask = padded["input_ids"].to(self.device), padded["attention_mask"].to(self.device)
        with torch.inference_mode():
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            mean = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
        if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) < 0.99).any():
            raise ValueError("invalid model output")
        return vectors

    def query(self, text):
        ids = self.tokenizer.encode("query: " + text, verbose=False)
        if len(ids) > 512:
            raise ValueError("query exceeds 512 tokens")
        return self.encode([ids])[0]


def devices():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in embed container")
    return [f"cuda:{i}" for i in range(torch.cuda.device_count())]


def check():
    import torch

    for device in devices():
        model = Encoder(device)
        vec = model.query("Прогноз погоды")
        inputs = [next(model.windows(t))[0] for t in ("Weather forecast for tomorrow", "Recipes for pasta")]
        scores = model.encode(inputs) @ vec
        print(device, torch.cuda.get_device_name(device), "weather / pasta:", scores.tolist())
        if scores[0] <= scores[1]:
            raise RuntimeError("multilingual smoke test failed")
        del model


def documents(folder):
    urls = pq.read_table(
        folder / "urls.parquet",
        columns=["url_id", "site_id"],
        filters=[("is_canonical", "=", True), ("match", "!=", "empty")],
    )
    sites = dict(zip(urls["url_id"].to_pylist(), urls["site_id"].to_pylist(), strict=True))
    offset = 0
    for batch in pq.ParquetFile(folder / "texts.parquet").iter_batches(
        batch_size=256, columns=["exact_url_id", "clean_text"]
    ):
        for uid, text in zip(*[col.to_pylist() for col in batch.columns], strict=True):
            if uid in sites:
                yield uid, sites.pop(uid), offset, text
            offset += 1
    if sites:
        raise ValueError("missing canonical texts")


def save_shard(model, docs, batch_size, path, minimum):
    def chunks():
        for uid, site, row, text in docs:
            for ids, start, end in model.windows(text):
                yield (uid, site, row, start, end), ids

    tmp = path.with_suffix(".part")
    count = 0
    with tmp.open("wb") as stream:
        for group in batched(chunks(), batch_size):
            meta, inputs = zip(*group, strict=True)
            vectors = model.encode(list(inputs))
            data = np.empty(len(group), dtype=DTYPE)
            for i, (fields, vector) in enumerate(zip(meta, vectors, strict=True)):
                data[i] = (*fields, vector)
            if count % 1024 == 0:
                reserve(path.parent, minimum + data.nbytes)
            data.tofile(stream)
            count += len(group)
    if count < len(docs):
        raise ValueError("incomplete shard")
    tmp.replace(path)
    return {"file": path.name, "chunks": count, "documents": len(docs), "sha256": checksum(path)}


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def valid(path, entry):
    return (
        path.is_file()
        and path.stat().st_size == entry["chunks"] * DTYPE.itemsize
        and checksum(path) == entry["sha256"]
    )


def build(folder, info, dest, limit, models, batch_size, minimum):
    total = min(limit or info["nonempty_groups"], info["nonempty_groups"])
    if not total:
        raise ValueError("no nonempty groups")
    dest.mkdir(parents=True, exist_ok=True)
    config = {
        "version": 1,
        "model": MODEL,
        "revision": REVISION,
        "files": info["files"],
        "limit": limit,
        "snapshot": info["snapshot"],
        "window": WINDOW,
        "overlap": OVERLAP,
        "dimensions": DIM,
        "shard": SHARD,
    }
    start = time.monotonic()
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = dest / "config.json"
        if cfg.exists() and json.loads(cfg.read_text()) != config:
            raise ValueError("incompatible index or dataset")
        atomic_json(cfg, config)
        entries = []
        done = 0
        docs = islice(documents(folder), total)
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            for wave in batched(enumerate(batched(docs, SHARD)), len(models)):
                jobs = []
                for model, (n, part) in zip(models, wave, strict=False):
                    path = dest / f"{n:06}.bin"
                    meta = path.with_suffix(".json")
                    old = json.loads(meta.read_text()) if meta.exists() else None
                    if (
                        old
                        and old["file"] == path.name
                        and old["documents"] == len(part)
                        and valid(path, old)
                    ):
                        entries.append(old)
                    else:
                        if (dest / "index.json").exists():
                            raise ValueError("completed index damaged")
                        jobs.append((meta, pool.submit(save_shard, model, part, batch_size, path, minimum)))
                for meta, job in jobs:
                    entry = job.result()
                    atomic_json(meta, entry)
                    entries.append(entry)
                done += sum(len(part) for _, part in wave)
                print(
                    f"{done}/{total} documents, {sum(e['chunks'] for e in entries)} chunks, "
                    f"{time.monotonic() - start:.1f}s",
                    flush=True,
                )
        if done != total:
            raise ValueError("document count mismatch")
        result = {
            **config,
            "documents": done,
            "chunks": sum(e["chunks"] for e in entries),
            "shards": sorted(entries, key=lambda e: e["file"]),
        }
        atomic_json(dest / "index.json", result)
        return result


def terms(text):
    return {word.casefold() for word in re.findall(r"\w+", text) if len(word) >= 3}


def patterns(query):
    """Short Russian place names can change their last vowel in oblique cases."""
    roots = set()
    for word in terms(query):
        if len(word) >= 7 and "а" <= word[0] <= "я":
            roots.add(word[:6] + r"\w*")
        elif len(word) == 6 and re.fullmatch("[а-яё]{5}[аыеу]", word):
            roots.add(word[:-1] + "[аыеу]")
        else:
            roots.add(word)
    return sorted(roots)


def matcher(query):
    parts = patterns(query)
    if not parts:
        return None
    return re.compile(r"\b(?:" + "|".join(f"({p})" for p in parts) + r")\b", re.IGNORECASE)


def window(text, regex):
    """Maximum distinct terms in a 300-character window, in one pass over matches."""
    if regex is None:
        return 0, 0
    latest = {}
    start = best = 0
    for match in regex.finditer(text):
        latest[match.lastindex] = match.start()
        left = max(0, match.end() - 300)
        latest = {term: pos for term, pos in latest.items() if pos >= left}
        if len(latest) > best:
            best = len(latest)
            start = max(left, min(min(latest.values()) - 60, len(text) - 300))
            if best == regex.groups:
                break
    return start, best


def excerpt(text, query):
    text = " ".join(text.split())
    start, count = window(text, matcher(query))
    return text[start : start + 300], count


def lexical_rows(file, query):
    """Stream matching texts in index order. Arrow skips nonmatching strings before Python."""
    # RE2 uses ASCII word boundaries, so prefilter literal stems only.
    stems = [re.match(r"\w+", p)[0] for p in patterns(query)]
    if not stems:
        return
    offset = 0
    for batch in file.iter_batches(batch_size=512, columns=["clean_text"]):
        col = batch.column(0)
        mask = pc.match_substring_regex(col, "|".join(stems), ignore_case=True)
        for i in pc.indices_nonzero(mask).to_pylist():
            yield offset + i, col[i].as_py()
        offset += len(col)


def rank(dest, index, query, k, file=None, keywords=None, minimum=0):
    """Retrieve independent semantic and lexical candidates from the same indexed groups."""
    best, lexical = [], []
    regex = matcher(keywords) if keywords else None
    matches = lexical_rows(file, keywords) if regex else iter(())
    current = next(matches, None)
    for entry in index["shards"]:
        path = dest / entry["file"]
        if not valid(path, entry):
            raise ValueError(f"index checksum mismatch: {path.name}")
        data = np.memmap(path, dtype=DTYPE, mode="r")
        scores = np.empty(len(data), dtype="f4")
        for start in range(0, len(data), 8192):
            part = data[start : start + 8192]
            scores[start : start + len(part)] = part["vector"].astype(np.float32) @ query
        ends = np.flatnonzero(data["group"][1:] != data["group"][:-1]) + 1
        begin = 0
        for end in [*ends, len(data)]:
            i = begin + int(scores[begin:end].argmax())
            uid, site, row = (int(data[i][field]) for field in ("group", "site", "row"))
            hit = (float(scores[i]), uid, site, row, int(data[i]["start"]), int(data[i]["end"]))
            heapq.heappush(best, hit)
            if len(best) > k:
                heapq.heappop(best)
            while current and current[0] < row:
                current = next(matches, None)
            if current and current[0] == row:
                candidate = None
                for j in range(begin, end):
                    a, b = int(data[j]["start"]), int(data[j]["end"])
                    passage = " ".join(current[1][a:b].split())
                    pos, n = window(passage, regex)
                    if n >= max(1, minimum) and not noisy_preview(passage[pos : pos + 300]):
                        match = (n, (float(scores[j]), uid, site, row, a, b))
                        if candidate is None or match > candidate:
                            candidate = match
                if candidate:
                    heapq.heappush(lexical, candidate)
                    if len(lexical) > k:
                        heapq.heappop(lexical)
            begin = end
    hits = set(best) if not minimum else set()
    hits.update(hit for _, hit in lexical)
    return sorted(hits, reverse=True)


def snippets(file, hits, query):
    """Read each required Parquet row group once, then restore semantic order."""
    ordered = sorted(enumerate(hits), key=lambda pair: pair[1][3])
    results = [None] * len(hits)
    cursor = base = 0
    for i in range(file.num_row_groups):
        if cursor == len(ordered):
            break
        stop = base + file.metadata.row_group(i).num_rows
        if ordered[cursor][1][3] < stop:
            table = file.read_row_group(i, columns=["exact_url_id", "clean_text"])
            while cursor < len(ordered) and ordered[cursor][1][3] < stop:
                idx, (score, uid, site, row, start, end) = ordered[cursor]
                if table["exact_url_id"][row - base].as_py() != uid:
                    raise ValueError("passage does not match document")
                text = table["clean_text"][row - base].as_py()[start:end]
                preview, matches = excerpt(text, query)
                results[idx] = {
                    "score": round(score, 5),
                    "group": uid,
                    "site": site,
                    "start": start,
                    "end": end,
                    "excerpt": preview,
                    "term_matches": matches,
                }
                cursor += 1
        base = stop
    if cursor != len(ordered):
        raise ValueError("missing document")
    return results


_CODE = re.compile(
    r"""\\u[0-9a-f]{4}|[“"][\w@.\[\]-]+["”]\s*:|\bfunction\s*\(|\bthis\.[\w$]+|"""
    r"""\b(?:var|rgba|url)\(--?|\b[\w-]+\s*:\s*[^;{}]{1,40}[;}]|\.createElement\(""",
    re.IGNORECASE,
)
_MENU = (
    "вход регистрация",
    "что нового",
    "устаревший браузер",
    "попробовать использовать другой",
    "новые комментарии",
    "рекомендуемый контент",
    "новые сообщения",
    "новые элементы каталога",
    "результаты не найдены",
    "назад сверху снизу",
    "обратная связь",
    "последняя активность",
    "ваш адрес электронной почты",
)


def noisy_preview(text):
    """Detect technical fragments and repeated forum controls in a displayed excerpt."""
    if (
        re.search(r"[a-fA-F0-9]{32,}", text)
        or text.strip().casefold().endswith("release notes")
        and len(text) < 40
    ):
        return True
    if len(re.findall(r"\.(?:querySelector|removeAttribute|textContent|classList|appendChild)\b", text)) >= 2:
        return True
    if "removed from the main search engine database" in text.casefold():
        return True
    if len(_CODE.findall(text)) >= 3:
        return True
    lower = text.casefold()
    return sum(label in lower for label in _MENU) >= 3


def select_results(rows, top, hybrid=False):
    def score(row):
        return row["score"] + (0.025 * min(row["term_matches"], 3) if hybrid else 0)

    # Navigation labels can change inside an otherwise identical advertisement.
    # Keep the strongest example and discount repeated previews in hybrid mode.
    clusters = []
    seen = set()
    groups = set()
    for row in sorted(rows, key=score, reverse=True):
        if hybrid and noisy_preview(row["excerpt"]):
            continue
        words = tuple(re.findall(r"\w+", row["excerpt"].casefold()))
        if not words or words in seen or row.get("group") in groups:
            continue
        seen.add(words)
        if "group" in row:
            groups.add(row["group"])
        triples = set(zip(words, words[1:], words[2:], strict=False))
        for i, (previous, leader, repeats) in enumerate(clusters):
            if (
                hybrid
                and min(len(triples), len(previous)) >= 16
                and (len(triples & previous) >= 0.70 * max(len(triples), len(previous)))
            ):
                clusters[i] = (previous, leader, repeats + 1)
                break
        else:
            clusters.append((triples, row, 0))
        if not hybrid and len(clusters) == top:
            break

    selected = []
    sites = {}

    def priority(cluster):
        _, row, repeats = cluster
        if not hybrid:
            return score(row)
        return score(row) - 0.015 * min(repeats, 3) - 0.02 * sites.get(row.get("site"), 0)

    while clusters and len(selected) < top:
        idx = max(range(len(clusters)), key=lambda i: priority(clusters[i]))
        _, row, _ = clusters.pop(idx)
        selected.append(row)
        if "site" in row:
            sites[row["site"]] = sites.get(row["site"], 0) + 1
    return selected


def validate(index, info, limit):
    total = min(info["nonempty_groups"], limit or info["nonempty_groups"])
    expected = {
        "version": 1,
        "model": MODEL,
        "revision": REVISION,
        "files": info["files"],
        "snapshot": info["snapshot"],
        "limit": limit,
        "window": WINDOW,
        "overlap": OVERLAP,
        "dimensions": DIM,
        "shard": SHARD,
        "documents": total,
    }
    if any(index.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible index")
    entries = index["shards"]
    if len(entries) != (total + SHARD - 1) // SHARD or sum(e["chunks"] for e in entries) != index["chunks"]:
        raise ValueError("incomplete index")
    for i, entry in enumerate(entries):
        if (
            entry["file"] != f"{i:06}.bin"
            or entry["documents"] != min(SHARD, total - SHARD * i)
            or entry["chunks"] < entry["documents"]
        ):
            raise ValueError(f"bad shard metadata {i}")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="./tp embed")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("download")
    sub.add_parser("check")
    for name in ("build", "search", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("snapshot", type=int)
        cmd.add_argument("--limit", type=int)
        if name == "search":
            cmd.add_argument("query")
            cmd.add_argument("--top", type=int, default=5)
            cmd.add_argument(
                "--min-terms", type=int, default=0, help="require distinct query terms in one hybrid preview"
            )
            cmd.add_argument("--hybrid", action="store_true", help="combine full-text and vector candidates")
        if name == "build":
            cmd.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.action == "download":
        download()
        return
    if args.action == "check":
        check()
        return
    if args.snapshot < 1 or (args.limit is not None and args.limit < 1):
        parser.error("snapshot and limit must be positive")
    if not 1 <= getattr(args, "batch", 1) <= 256 or not 1 <= getattr(args, "top", 1) <= 100:
        parser.error("batch must be 1..256 and top 1..100")
    folder = export.dataset(Path("/datasets"), args.snapshot, None)
    dest = Path("/embeddings") / f"{args.snapshot}-e5-v1-{args.limit or 'full'}"
    try:
        print("Checking Parquet files...", flush=True)
        info = export.verify(folder, args.snapshot, None)
        if args.action == "build":
            cards = devices()
            print(f"Loading {MODEL} on {cards}", flush=True)
            models = [Encoder(d) for d in cards]
            result = build(
                folder,
                info,
                dest,
                args.limit,
                models,
                args.batch,
                int(float(os.getenv("MIN_FREE_GB", "20")) * 1024**3),
            )
            print(f"indexed {result['documents']} documents, {result['chunks']} vectors")
            return
        index = json.loads((dest / "index.json").read_text())
        validate(index, info, args.limit)
        if args.action == "verify":
            for n, entry in enumerate(index["shards"]):
                if entry["file"] != f"{n:06}.bin" or not valid(dest / entry["file"], entry):
                    raise ValueError(f"bad shard {n}")
            print(f"verified {index['documents']} documents, {index['chunks']} vectors")
            return
        if not args.query.strip():
            parser.error("empty query")
        if (
            args.min_terms < 0
            or args.min_terms > len(patterns(args.query))
            or (args.min_terms and not args.hybrid)
        ):
            parser.error("--min-terms requires --hybrid and cannot exceed the number of searchable terms")
        query = Encoder(devices()[0]).query(args.query)
        file = pq.ParquetFile(folder / "texts.parquet")
        hits = rank(
            dest,
            index,
            query,
            max(100 if args.hybrid else 50, args.top * 4),
            file,
            args.query if args.hybrid else None,
            args.min_terms,
        )
        rows = snippets(file, hits, args.query)
        selected = select_results(rows, args.top, args.hybrid)
        if not selected:
            print("No usable previews among the candidates.", flush=True)
        for row in selected:
            print(json.dumps(row, ensure_ascii=False))
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"embed failed: {exc}\n")


if __name__ == "__main__":
    main()
