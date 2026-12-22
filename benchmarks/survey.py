"""How many fine-tunes on the Hub are merged LoRAs?   survey.py BASE [MIRROR]

Takes 30 random models that name BASE as the model they were fine-tuned from, and looks at one
attention and one MLP matrix of each (first 768 rows, first 1,536 columns, read with range
requests, nothing is stored). MIRROR is where to read the base from if BASE itself is gated.

A matrix counts as low rank if its change has at most a fifth of the full rank above rounding
noise, and adding just that part to the base gives at least 80% of the stored weights exactly
and at least halves the number of wrong ones.
"""

import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from unmerge.numbers import interval, round_to, to_float, unordered

HUB = "https://huggingface.co"
NAMES = ["model.layers.8.self_attn.q_proj.weight", "model.layers.8.mlp.down_proj.weight"]
WANTED, ROWS, COLS = 30, 768, 1536
session = requests.Session()


def get(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for i in range(4):
        r = session.get(url, headers=headers, timeout=60)
        if r.status_code in (200, 206):
            return r
        if r.status_code in (401, 403, 404):
            break
        time.sleep(3 * (i + 1))
    raise RuntimeError(r.status_code)


def header(repo, file):
    url = f"{HUB}/{repo}/resolve/main/{file}"
    n = struct.unpack("<Q", get(url, 0, 7).content)[0]
    return json.loads(get(url, 8, 7 + n).content), 8 + n


def find(repo):
    """Which file holds each tensor."""
    names = [x["rfilename"] for x in get(f"{HUB}/api/models/{repo}").json()["siblings"]]
    files = [f for f in names if f.endswith(".safetensors") and "adapter" not in f and "/" not in f]
    if not files:
        raise RuntimeError("no safetensors")
    if "model.safetensors.index.json" in names and len(files) > 1:
        url = f"{HUB}/{repo}/resolve/main/model.safetensors.index.json"
        return get(url).json()["weight_map"]
    return dict.fromkeys(header(repo, files[0])[0], files[0])


def corner(repo, where, name):
    spec, start = header(repo, where[name])
    dtype, (n, m) = spec[name]["dtype"], spec[name]["shape"]
    size = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
    if size is None:
        raise RuntimeError("dtype " + dtype)
    a = start + spec[name]["data_offsets"][0]
    rows = min(ROWS, n)
    raw = get(f"{HUB}/{repo}/resolve/main/{where[name]}", a, a + rows * m * size - 1).content
    bits = np.frombuffer(raw, "<u2" if size == 2 else "<u4").reshape(rows, m)[:, :COLS]
    return bits, dtype, (n, m)


def judge(base, bits, dtype):
    new = to_float(bits, dtype).astype(np.float64)
    change = new - base
    changed = float((change != 0).mean())
    if changed == 0:
        return {"kind": "same"}
    U, s, V = np.linalg.svd(change, full_matrices=False)
    half = interval(bits, dtype)[1]
    noise = np.sqrt((half**2).mean() / 3) * (np.sqrt(change.shape[0]) + np.sqrt(change.shape[1]))
    r = int((s > 1.3 * noise).sum())
    guess = to_float(unordered(round_to(base + (U[:, :r] * s[:r]) @ V[:r], dtype)[0], dtype), dtype)
    wrong = float((guess != new).mean())
    low = 1 <= r <= 0.2 * min(change.shape) and wrong <= 0.2 and wrong <= changed / 2
    return {
        "kind": "low" if low else "other",
        "rank": r,
        "changed": round(changed, 3),
        "wrong": round(wrong, 4),
    }


def main(base, source):
    where = find(source)
    ours = {k: corner(source, where, k) for k in NAMES}
    listed = set()
    for b in {base, source}:
        url = f"{HUB}/api/models?filter=base_model:finetune:{b}&sort=createdAt&direction=-1&limit=1000"
        listed |= {m["id"] for m in get(url).json()}
    listed = sorted(listed)
    order = [listed[i] for i in np.random.default_rng(1).permutation(len(listed))][:90]

    def one(model):
        try:
            where, row = find(model), {"model": model}
            for k in NAMES:
                bits, dtype, shape = corner(model, where, k)
                if shape != ours[k][2]:
                    return {"model": model, "error": "shape"}
                old = to_float(ours[k][0], ours[k][1]).astype(np.float64)
                row[k.split(".")[3]] = judge(old, bits, dtype)
                row["dtype"] = dtype
            return row
        except Exception as e:
            return {"model": model, "error": str(e)[:50]}

    rows = []
    for a in range(0, len(order), 15):
        with ThreadPoolExecutor(5) as ex:
            rows += ex.map(one, order[a : a + 15])
        if sum("error" not in x for x in rows) >= WANTED:
            break
    read = [x for x in rows if "error" not in x][:WANTED]
    low = sum("low" in (x["self_attn"]["kind"], x["mlp"]["kind"]) for x in read)
    print(f"{base}: {len(listed)} listed, {low} of {len(read)} are merged LoRAs")
    out = Path(__file__).parent / "results" / f"survey2_{base.split('/')[-1]}.json"
    errors = [x for x in rows if "error" in x]
    out.write_text(
        json.dumps({"base": base, "listed": len(listed), "read": read, "errors": errors}, indent=1)
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[-1])
