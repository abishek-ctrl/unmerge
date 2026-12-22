"""Read safetensors checkpoints as bit patterns, without converting anything."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FLOATS = ("BF16", "F16", "F32")
RAW = {"BF16": "<u2", "F16": "<u2", "F32": "<u4"}


@dataclass
class Entry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data: np.ndarray  # bytes, mapped from disk

    def bits(self) -> np.ndarray:
        return np.frombuffer(self.data, RAW[self.dtype]).reshape(self.shape)


class TensorFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = struct.pack("<Q", n) + f.read(n)
        spec = json.loads(self.head[8:])
        spec.pop("__metadata__", None)
        size = self.path.stat().st_size
        body = np.memmap(self.path, np.uint8, "r") if size else np.zeros(0, np.uint8)
        body = body[len(self.head) :]
        self.entries = []
        at = 0
        for name, v in sorted(spec.items(), key=lambda kv: kv[1]["data_offsets"]):
            a, b = v["data_offsets"]
            if a != at:
                raise ValueError(f"{path}: gap before {name}")
            self.entries.append(Entry(name, v["dtype"], tuple(v["shape"]), body[a:b]))
            at = b
        if at != len(body):
            raise ValueError(f"{path}: {len(body) - at} bytes after the last tensor")


def locate(where: str | Path) -> Path:
    """A folder or file on disk, or a model id on the Hugging Face Hub."""
    path = Path(where).expanduser()
    if path.exists():
        return path
    if str(where).count("/") == 1 and not str(where).startswith((".", "~", "/")):
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise SystemExit(
                "downloading from the Hub needs: pip install huggingface_hub"
            ) from None
        keep = ["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.md"]
        return Path(snapshot_download(str(where), allow_patterns=keep))
    raise FileNotFoundError(where)


class Base:
    """All tensors of the base model by name."""

    def __init__(self, where: str | Path):
        path = locate(where)
        files = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors in {path}")
        self.tensors = {e.name: e for f in files for e in TensorFile(f).entries}

    def match(self, entry: Entry) -> Entry | None:
        """The tensor this one was most likely made from."""

        def fits(e: Entry | None) -> bool:
            return (
                e is not None
                and e.dtype in FLOATS
                and len(e.shape) == len(entry.shape)
                and e.shape[1:] == entry.shape[1:]
            )

        if fits(found := self.tensors.get(entry.name)):
            return found
        if entry.name.endswith("lm_head.weight"):  # tied in the base, written out in the copy
            for name, e in self.tensors.items():
                if name.endswith("embed_tokens.weight") and fits(e):
                    return e
        for short, long in ((entry.name, None), (None, entry.name)):
            hits = [
                e
                for name, e in self.tensors.items()
                if (name.endswith("." + short) if short else long.endswith("." + name)) and fits(e)
            ]
            if len(hits) == 1:
                return hits[0]
        return None
