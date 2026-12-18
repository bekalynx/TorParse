"""Raw page store: zstd files named by the SHA-256 of their uncompressed content."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import zstandard


@dataclass(frozen=True)
class Blob:
    sha256: bytes
    size_raw: int
    size_stored: int


class BlobStore:
    def __init__(self, root: str | Path, level: int = 9):
        self.root = Path(root)
        self.level = level

    def path(self, sha: bytes) -> Path:
        h = sha.hex()
        return self.root / h[:2] / h[2:4] / f"{h}.zst"

    def put(self, data: bytes) -> Blob:
        """Store once and durably; safe with concurrent writers and crashes."""
        sha = hashlib.sha256(data).digest()
        path = self.path(sha)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            packed = zstandard.ZstdCompressor(level=self.level).compress(data)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(packed)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        return Blob(sha, len(data), path.stat().st_size)

    def delete(self, sha: bytes) -> None:
        self.path(sha).unlink(missing_ok=True)

    def get(self, sha: bytes) -> bytes:
        data = zstandard.ZstdDecompressor().decompress(self.path(sha).read_bytes())
        if hashlib.sha256(data).digest() != sha:
            raise OSError(f"corrupt blob {sha.hex()}")
        return data
