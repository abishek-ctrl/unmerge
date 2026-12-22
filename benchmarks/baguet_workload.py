"""The "LoRA Fine-Tune (12 FP16 layers)" workload that baguet-rewind 1.1.8 publishes: 6.29 MB -> 453.0 KB.

Same seed, shapes and scales as its bench.py, regenerated here. Their package is not run.
"""

import json
import tempfile
from pathlib import Path

import numpy as np

from unmerge import pack, summary, unpack

rng = np.random.default_rng(2026)
base, target = {}, {}
for i in range(10):
    w = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float16)
    base[f"model.layers.{i}.mlp.weight"] = target[f"model.layers.{i}.mlp.weight"] = w
for name in ("model.layers.10.self_attn.q_proj.weight", "model.layers.11.self_attn.v_proj.weight"):
    w = rng.normal(0.0, 0.02, size=(512, 512)).astype(np.float16)
    u = rng.normal(0.0, 0.005, size=(512, 8)).astype(np.float16)
    v = rng.normal(0.0, 0.005, size=(8, 512)).astype(np.float16)
    base[name], target[name] = (
        w,
        (w.astype(np.float32) + u.astype(np.float32) @ v.astype(np.float32)).astype(np.float16),
    )


def write(path, tensors):
    head, at = {}, 0
    for k, x in tensors.items():
        head[k] = {"dtype": "F16", "shape": list(x.shape), "data_offsets": [at, at + x.nbytes]}
        at += x.nbytes
    text = json.dumps(head).encode()
    path.write_bytes(
        len(text).to_bytes(8, "little") + text + b"".join(x.tobytes() for x in tensors.values())
    )


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    write(d / "base.safetensors", base)
    write(d / "new.safetensors", target)
    index = pack(d / "base.safetensors", d / "new.safetensors", d / "x.unmerge")
    back = unpack(d / "x.unmerge", d / "base.safetensors", d / "back")[0]
    size = (d / "x.unmerge").stat().st_size
    same = back.read_bytes() == (d / "new.safetensors").read_bytes()
changed = sum(float((base[k] != target[k]).mean()) for k in list(base)[10:]) / 2
row = {
    "packed": size,
    "published_by_baguet_rewind": 453000,
    "identical": same,
    "ranks": summary(index)["ranks"],
    "entries_changed_in_the_two_layers": round(changed, 3),
}
print(row)
(Path(__file__).parent / "results").mkdir(exist_ok=True)
(Path(__file__).parent / "results" / "baguet_workload.json").write_text(json.dumps(row, indent=1))
