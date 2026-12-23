"""run.py for a model that does not fit on the disk: fetches, packs and rebuilds it in pieces.

python benchmarks/stream.py BASE_ID MODEL_ID [device] [pieces]     ->  results/<model>.json

A piece is a run of neighbouring tensors, about half a layer of a 7B model. It is written to two real
.safetensors files, packed, rebuilt with the normal functions, and deleted. The rebuilt bytes of
all pieces, in order, must give the SHA-256 that the Hub publishes for each original file. A run that
was stopped goes on after the last finished piece.
"""

import hashlib
import json
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import rivals

from unmerge import matrix, pack, summary, unpack
from unmerge.checkpoint import Base

HUB, PIECE = "https://huggingface.co", 250_000_000
base, model = sys.argv[1], sys.argv[2]
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
HERE = Path(__file__).parent
work = HERE / "data" / model.split("/")[-1]
saved = work.with_suffix(".rows.json")


def get(url, start=None, end=None):
    """The bytes start..end of a file, tried again if the connection breaks."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    for i in range(6):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            if start is None or len(r.content) == end - start:
                return r.content
        except requests.RequestException as e:
            print(f"  again after {type(e).__name__}", flush=True)
        time.sleep(2**i)
    raise RuntimeError(url)


def files(repo):
    """Every .safetensors shard: header, tensors in file order, published checksum."""
    info = json.loads(get(f"{HUB}/api/models/{repo}?blobs=true"))
    out = []
    for x in info["siblings"]:
        name = x["rfilename"]
        if name.endswith(".safetensors") and "/" not in name and "consolidated" not in name:
            url = f"{HUB}/{repo}/resolve/{info['sha']}/{name}"
            n = struct.unpack("<Q", get(url, 0, 8))[0]
            head = get(url, 0, 8 + n)
            spec = json.loads(head[8:])
            spec.pop("__metadata__", None)
            rows = sorted(spec.items(), key=lambda kv: kv[1]["data_offsets"])
            out.append({"url": url, "head": head, "rows": rows, "size": x["size"]})
            out[-1]["sha256"] = x["lfs"]["sha256"]
    return info["sha"], out


def save(path, tensors):
    spec, at = {}, 0
    for name, v, data in tensors:
        spec[name] = {**v, "data_offsets": [at, at + len(data)]}
        at += len(data)
    head = json.dumps(spec).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for *_, data in tensors:
            f.write(data)


def fetch(file, rows, folder):
    """Write this piece of the model, and the tensors of the same name in the base."""
    if shutil.disk_usage(HERE).free < 5e9:
        raise SystemExit("less than 5 GB of disk left")
    folder.mkdir(parents=True)

    def tensor(url, start, name, v):
        a, b = v["data_offsets"]
        return name, v, get(url, start + a, start + b)

    with ThreadPoolExecutor(6) as pool:
        new = [pool.submit(tensor, file["url"], len(file["head"]), *r) for r in rows]
        old = [pool.submit(tensor, *where[k], k, base_spec[k]) for k, _ in rows if k in where]
        save(folder / "new.safetensors", [j.result() for j in new])
        save(folder / "base.safetensors", [j.result() for j in old])
    return folder


def pieces(file):
    run, size = [], 0
    for name, v in file["rows"]:
        n = v["data_offsets"][1] - v["data_offsets"][0]
        if run and size + n > PIECE:
            yield run
            run, size = [], 0
        run.append((name, v))
        size += n
    yield run


def measure(folder):
    """Pack, rebuild, and give the rebuilt tensor bytes to the checksum of the file."""
    old, new, out = folder / "base.safetensors", folder / "new.safetensors", folder / "x.unmerge"
    t = time.time()
    index = pack(old, new, out, device=device)
    row = {"pack_s": time.time() - t, "packed": out.stat().st_size}
    t = time.time()
    back = unpack(out, old, folder / "back")[0]
    row["unpack_s"] = time.time() - t
    n = struct.unpack("<Q", back.open("rb").read(8))[0]
    body = np.memmap(back, np.uint8, "r")[8 + n :]
    piece = hashlib.sha256()
    for i in range(0, len(body), 2**26):
        check.update(body[i : i + 2**26])
        piece.update(body[i : i + 2**26])
    row["sha256"] = piece.hexdigest()
    s = summary(index)
    row |= {"modes": s["modes"], "ranks": s["ranks"]}
    b, m = Base(old), Base(new)
    tensors = index["files"][0]["tensors"]
    changed = [r["name"] for r in tensors if r["mode"] != "same"]
    with ThreadPoolExecutor(3) as pool:
        found = list(pool.map(lambda k: rivals.sizes(b.match(m.tensors[k]), m.tensors[k]), changed))
    row["rivals"] = np.array(found).reshape(-1, 3).sum(0).tolist()
    low = [r for r in tensors if r["mode"] == "lowrank"]
    row["wrong_fit"] = [r["info"]["wrong"] for r in low]
    row["svd"] = []
    for r in low[::4]:  # what a plain SVD plus corrections would need
        o, k = b.match(m.tensors[r["name"]]), m.tensors[r["name"]]
        p = matrix.pack_lowrank(o.bits(), o.dtype, k.bits(), k.dtype, 0, device)
        row["svd"].append([len(p.data), r["at"][1], p.info["wrong"]])
    return row


def again(file, run, row):
    """Give a piece from an earlier run to the checksum: the original bytes, if they are the same."""
    piece, at = hashlib.sha256(), len(file["head"])
    a, end = run[0][1]["data_offsets"][0], run[-1][1]["data_offsets"][1]
    for i in range(a, end, 2**26):
        data = get(file["url"], at + i, at + min(i + 2**26, end))
        check.update(data)
        piece.update(data)
    if piece.hexdigest() != row["sha256"]:
        raise SystemExit(f"the piece rebuilt earlier was wrong: {run[0][0]}")


shutil.rmtree(work, ignore_errors=True)
base_sha, base_files = files(base)
model_sha, model_files = files(model)
where = {k: (f["url"], len(f["head"])) for f in base_files for k, _ in f["rows"]}
base_spec = {k: v for f in base_files for k, v in f["rows"]}
rows, same = [], []
todo = [(f, p) for f in model_files for p in pieces(f)][:limit]
if saved.exists() and limit is None:
    old = json.loads(saved.read_text())
    if old["revisions"] == [base_sha, model_sha]:
        rows, same = old["rows"], old["same"]
start = len(rows)
print(f"{len(model_files)} files, {len(todo)} pieces, {start} done before", flush=True)
for i, (file, run) in enumerate(todo[:start]):
    if i == 0 or file is not todo[i - 1][0]:
        check = hashlib.sha256(file["head"])
    if len(same) == model_files.index(file):  # finished files have been checked
        again(file, run, rows[i])
with ThreadPoolExecutor(1) as ahead:  # the next piece downloads while this one is packed
    jobs = (
        {start: ahead.submit(fetch, *todo[start], work / str(start))} if start < len(todo) else {}
    )
    for i, (file, run) in list(enumerate(todo))[start:]:
        if i == 0 or file is not todo[i - 1][0]:
            check = hashlib.sha256(file["head"])
        folder = jobs.pop(i).result()
        if i + 1 < len(todo):
            jobs[i + 1] = ahead.submit(fetch, *todo[i + 1], work / str(i + 1))
        rows.append(measure(folder))
        shutil.rmtree(folder)
        r = rows[-1]
        print(
            f"{i + 1}/{len(todo)} {run[0][0]}: {sum(m['raw'] for m in r['modes'].values()) / 1e6:.0f}"
            f" -> {r['packed'] / 1e6:.2f} MB, rivals {[round(x / 1e6, 1) for x in r['rivals'][1:]]},"
            f" ranks {r['ranks']}, pack {r['pack_s']:.0f} s, unpack {r['unpack_s']:.0f} s",
            flush=True,
        )
        if i + 1 == len(todo) or todo[i + 1][0] is not file:
            same.append(check.hexdigest() == file["sha256"])
            print("  file identical to the published checksum:", same[-1], flush=True)
        state = {"revisions": [base_sha, model_sha], "rows": rows, "same": same}
        saved.write_text(json.dumps(state))

modes, ranks = {}, {}
for r in rows:
    for k, m in r["modes"].items():
        for x in m:
            modes.setdefault(k, dict.fromkeys(m, 0))[x] += m[x]
    for k, n in r["ranks"].items():
        ranks[int(k)] = ranks.get(int(k), 0) + n  # text when it comes from the saved file
zstd, xor, diff = np.sum([r["rivals"] for r in rows], 0).tolist()
svd = np.array([x for r in rows for x in r["svd"]]).reshape(-1, 3)
total = lambda k: sum(r[k] for r in rows)  # noqa: E731
result = {
    "model": model,
    "revision": model_sha,
    "base": base,
    "base_revision": base_sha,
    "device": device,
    "pieces": len(rows),
    "bytes": sum(f["size"] for f in model_files),
    "pack_s": round(total("pack_s"), 1),
    "packed": total("packed") + sum(len(f["head"]) for f in model_files),
    "unpack_s": round(total("unpack_s"), 1),
    "identical": all(same) and limit is None,
    "modes": modes,
    "ranks": ranks,
    "zstd": zstd,
    "xor_zstd": xor,
    "ordered_diff": diff,
    "svd_over_fit": round(svd[:, 0].sum() / svd[:, 1].sum(), 3) if len(svd) else None,
    "wrong_svd": round(svd[:, 2].mean(), 4) if len(svd) else None,
    "wrong_fit": round(float(np.mean([w for r in rows for w in r["wrong_fit"]] or [0])), 4),
}
if limit is None:
    (HERE / "results" / f"{model.split('/')[-1]}.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
