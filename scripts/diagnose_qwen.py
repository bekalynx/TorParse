"""Offline Qwen differential test for the installed M10 image. No archive inputs."""

import gc
import hashlib
import time

import torch
import transformers

from torparse.classify import Classifier
from torparse.llm_weights import FOLDER, REVISION

# SHA256 (not Xet hashes) from the Qwen/Qwen2.5-7B-Instruct weight file pages.
PIN = "a09a35458c702b33eeacc393d103063234e8bc28"
SHARDS = (
    "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
    "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
    "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
    "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",
)


def verify(folder, revision, expected=SHARDS):
    if revision != PIN:
        raise ValueError("diagnostic does not cover this revision")
    bad = []
    for n, sha in enumerate(expected, 1):
        path = folder / f"model-{n:05}-of-{len(expected):05}.safetensors"
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        print(path.name, "OK" if sha == actual else f"MISMATCH {actual}")
        if sha != actual:
            bad.append(path.name)
    if bad:
        raise ValueError(f"weights differ from reference: {bad}")


@torch.inference_mode()
def probe(engine, reference=None):
    tok = engine.tok
    model = engine.model
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2? Reply with only the digit."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(engine.device)
    token_id = tok.encode("4", add_special_tokens=False)[0]
    start = time.monotonic()
    logits = model(**inputs, use_cache=False).logits[0, -1].float().cpu()
    print("first pass seconds", round(time.monotonic() - start, 2), "dtype", model.dtype)
    if not torch.isfinite(logits).all():
        print("FAIL: non-finite first logits")
        return None
    print(
        "top token",
        repr(tok.decode([logits.argmax().item()])),
        "rank of 4",
        int((logits > logits[token_id]).sum()) + 1,
    )
    if reference is not None:
        print(
            "vs CPU max absolute difference",
            float((reference - logits).abs().max()),
            "cosine",
            float(torch.nn.functional.cosine_similarity(reference, logits, dim=0)),
        )
    for cache in (False, True):
        start = time.monotonic()
        ids = model.generate(
            **inputs,
            max_new_tokens=6,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            use_cache=cache,
        )
        answer = tok.decode(ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        print(f"cache={cache} reply={answer!r} seconds={time.monotonic() - start:.2f}")
    return logits


def main():
    print("torch", torch.__version__, "CUDA", torch.version.cuda, "transformers", transformers.__version__)
    verify(FOLDER, REVISION)
    torch.set_num_threads(8)
    count = min(2, torch.cuda.device_count())
    plans = [("cpu", None)] + [(f"cuda:{i}", None) for i in range(count)]
    if count == 2:
        plans.append(("cuda:0", "cuda:1"))
    ref = None
    for device, second in plans:
        print("Testing", device, second or "", "FP32")
        if device != "cpu" and second is None:
            free = torch.cuda.mem_get_info(device)[0] / 2**30
            print(f"{free:.2f} GiB free")
            if free < 30.5:
                print("SKIP: insufficient headroom for single-device FP32")
                continue
        engine = None
        try:
            engine = Classifier(device, second=second)
            result = probe(engine, ref)
            if device == "cpu":
                ref = result
        except (RuntimeError, ValueError) as exc:
            print("FAIL", str(exc)[:400])
        finally:
            del engine
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
