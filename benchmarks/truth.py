"""Is the recovered update the one that was merged? Real public adapters, merged with PEFT in bf16.

python benchmarks/truth.py            ->  results/truth.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import requests
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

from unmerge import matrix
from unmerge.numbers import to_float

BASE, WANT = "Qwen/Qwen2.5-0.5B-Instruct", 3
device = "mps" if torch.backends.mps.is_available() else "cpu"
listed = requests.get(
    f"https://huggingface.co/api/models?filter=base_model:adapter:{BASE}&sort=createdAt&direction=-1&limit=1000",
    timeout=60,
).json()
ids = sorted(m["id"] for m in listed)
ids = [ids[i] for i in np.random.default_rng(0).permutation(len(ids))]
bits = lambda t: t.contiguous().view(torch.uint16).numpy()  # noqa: E731
out = {}
for name in ids:
    if len(out) == WANT:
        break
    try:
        path = snapshot_download(
            name, allow_patterns=["adapter_config.json", "adapter_model.safetensors"]
        )
        cfg = json.loads((Path(path) / "adapter_config.json").read_text())
        if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg["r"] > 64:
            continue
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
        peft = PeftModel.from_pretrained(model, path)
    except Exception as e:
        print("skipped", name, type(e).__name__, file=sys.stderr)
        continue
    layers = {
        k: m for k, m in peft.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A
    }
    names = sorted(layers)[:: max(1, len(layers) // 12)]  # a dozen matrices, spread over the model
    truth = {
        k: (
            layers[k].lora_B["default"].weight.double()
            @ layers[k].lora_A["default"].weight.double()
            * layers[k].scaling["default"]
        )
        .detach()
        .numpy()
        for k in names
    }
    before = {k: bits(layers[k].base_layer.weight.detach().clone()) for k in names}
    peft.merge_and_unload()
    rows = []
    for k in names:
        after = bits(layers[k].base_layer.weight.detach())
        want = truth[k]
        size = np.linalg.norm(want)
        if not size or np.array_equal(after, before[k]):
            continue
        row = {
            "module": k,
            "true_rank": cfg["r"],
            "size_of_update_vs_weights": size / np.linalg.norm(to_float(before[k], "BF16")),
        }
        for label, rounds in (("svd", 0), ("fit", 16), ("fit_long", 80)):
            p = matrix.pack_lowrank(before[k], "BF16", after, "BF16", rounds, device)
            if p is None:
                row[label] = None
                continue
            f = matrix.factors_of(p, after.shape)
            row |= {
                "rank": p.info["rank"],
                label: float(np.linalg.norm(f.product() - want) / size),
                label + "_wrong": p.info["wrong"],
            }
        rows.append(row)
    if not rows:
        continue
    out[name] = rows
    found = [r for r in rows if r["fit"] is not None and r["svd"] is not None]
    med = lambda f, found=found: float(np.median([f(r) for r in found]))  # noqa: E731
    print(
        name,
        f"rank {cfg['r']}, {len(found)} of {len(rows)} found low rank; ranks {sorted({r['rank'] for r in found})}; median relative error svd {med(lambda r: r['svd']):.4f} fit {med(lambda r: r['fit']):.4f} long {med(lambda r: r['fit_long']):.4f}; svd/fit {med(lambda r: r['svd'] / r['fit']):.1f}x, svd/long {med(lambda r: r['svd'] / r['fit_long']):.1f}x",
        flush=True,
    )
(Path(__file__).parent / "results").mkdir(exist_ok=True)
(Path(__file__).parent / "results" / "truth.json").write_text(json.dumps(out, indent=1))
