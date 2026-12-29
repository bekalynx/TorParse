"""Download only the pinned public M10 model during image build."""

from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
FOLDER = Path("/qwen")


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REVISION,
        local_dir=FOLDER,
        allow_patterns=["*.safetensors", "*.json", "merges.txt", "LICENSE"],
    )
    FOLDER.chmod(0o755)
    weights = list(FOLDER.glob("*.safetensors"))
    if len(weights) != 4:
        raise RuntimeError("incomplete Qwen weights")
    for file in FOLDER.iterdir():
        if file.is_file():
            file.chmod(0o644)
