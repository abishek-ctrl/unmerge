"""Write the recovered low-rank update as a PEFT LoRA adapter."""

from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np

from . import matrix
from .archive import read_index


def export(packed: str | Path, out: str | Path) -> dict:
    """Returns what was written and which changed tensors a LoRA cannot hold."""
    index = read_index(packed)
    blob = np.memmap(packed, np.uint8, "r")
    tensors, ranks, left_out = {}, {}, []
    for spec in index["files"]:
        if "tensors" not in spec:
            continue
        head = json.loads(_head(blob, spec)[8:])
        for r in spec["tensors"]:
            if r["mode"] != "lowrank" or not r["name"].endswith(".weight"):
                if r["mode"] != "same":
                    left_out.append(r["name"])
                continue
            a, n = r["at"]
            p = matrix.Packed("lowrank", blob[a : a + n].tobytes())
            f = matrix.factors_of(p, tuple(head[r["name"]]["shape"]))
            module = r["name"].removesuffix(".weight")
            key = f"base_model.model.{module}"
            tensors[f"{key}.lora_A.weight"] = np.ldexp(f.a.astype("<f4"), f.pa[:, None])
            tensors[f"{key}.lora_B.weight"] = np.ldexp(f.b.astype("<f4"), f.pb)
            ranks[module] = len(f.pb)
    if not ranks:
        raise ValueError("no low-rank tensors in this file")
    r = Counter(ranks.values()).most_common(1)[0][0]
    odd = {m: k for m, k in ranks.items() if k != r}
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": index["base"],
        "r": r,
        "lora_alpha": r,  # scaling 1: the strength is already in the factors
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(ranks),
        "rank_pattern": odd,
        "alpha_pattern": odd,
        "inference_mode": True,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2))
    _save(out / "adapter_model.safetensors", tensors)
    return {"modules": len(ranks), "ranks": sorted(set(ranks.values())), "left_out": left_out}


def _head(blob: np.ndarray, spec: dict) -> bytes:
    import zlib

    a, n = spec["at"]
    return zlib.decompress(blob[a : a + n].tobytes())


def _save(path: Path, tensors: dict[str, np.ndarray]) -> None:
    head, at = {"__metadata__": {"format": "pt"}}, 0
    for name, v in tensors.items():
        v = np.ascontiguousarray(v, "<f4")
        tensors[name] = v
        head[name] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + v.nbytes]}
        at += v.nbytes
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for v in tensors.values():
            f.write(v.tobytes())
