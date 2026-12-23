"""Pack one model, rebuild it, compare the bytes, and measure the lossless rivals on the same file.

python benchmarks/run.py BASE_FOLDER MODEL_FOLDER MODEL_ID [device]     ->  results/<model>.json
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rivals

from unmerge import matrix, pack, summary, unpack
from unmerge.checkpoint import Base

base, model, name = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]), sys.argv[3]
device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
HERE = Path(__file__).parent
file = model / "model.safetensors"
packed, back = model / "out.unmerge", model / "back"
row = {"model": name, "device": device, "bytes": file.stat().st_size}

t = time.time()
index = pack(base, file, packed, device=device)
row["pack_s"] = round(time.time() - t, 1)
row["packed"] = packed.stat().st_size
t = time.time()
rebuilt = unpack(packed, base, back)[0]
row["unpack_s"] = round(time.time() - t, 1)
a, b = np.memmap(file, np.uint8, "r"), np.memmap(rebuilt, np.uint8, "r")
row["identical"] = len(a) == len(b) and all(
    np.array_equal(a[i : i + 2**26], b[i : i + 2**26]) for i in range(0, len(a), 2**26)
)
rebuilt.unlink()
s = summary(index)
row |= {
    "modes": s["modes"],
    "ranks": s["ranks"],
    "dtypes": sorted({e.dtype for e in Base(file).tensors.values()}),
}

# rivals: every one skips unchanged tensors for free, as they do
old, new = Base(base), Base(file)
changed = [r["name"] for f in index["files"] for r in f.get("tensors", []) if r["mode"] != "same"]


t = time.time()
with ThreadPoolExecutor(3) as pool:
    found = pool.map(lambda k: rivals.sizes(old.match(new.tensors[k]), new.tensors[k]), changed)
    sizes = np.array(list(found)).reshape(-1, 3).sum(0)
row |= {
    "zstd": int(sizes[0]),
    "xor_zstd": int(sizes[1]),
    "ordered_diff": int(sizes[2]),
    "rivals_s": round(time.time() - t, 1),
}

# what a plain SVD plus corrections would need, on every fourth low-rank tensor
low = [r for f in index["files"] for r in f.get("tensors", []) if r["mode"] == "lowrank"][::4]
if low:
    pick = [(old.match(new.tensors[r["name"]]), new.tensors[r["name"]]) for r in low]
    svd = [matrix.pack_lowrank(o.bits(), o.dtype, n.bits(), n.dtype, 0, device) for o, n in pick]
    row["svd_over_fit"] = round(
        sum(len(p.data) for p in svd if p)
        / sum(r["at"][1] for r, p in zip(low, svd, strict=True) if p),
        3,
    )
    row["wrong_svd"] = round(float(np.mean([p.info["wrong"] for p in svd if p])), 4)
    row["wrong_fit"] = round(float(np.mean([r["info"]["wrong"] for r in low])), 4)
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / f"{name.split('/')[-1]}.json").write_text(json.dumps(row, indent=1))
best = min(row["xor_zstd"], row["ordered_diff"])
print(
    name,
    f"{row['bytes'] / 1e6:.0f} MB -> {row['packed'] / 1e6:.1f} MB | best rival {best / 1e6:.1f} MB ({best / row['packed']:.1f}x ours) | identical {row['identical']} | pack {row['pack_s']} s, unpack {row['unpack_s']} s | svd {row.get('svd_over_fit')}x, wrong {row.get('wrong_svd')} -> {row.get('wrong_fit')}",
    flush=True,
)
