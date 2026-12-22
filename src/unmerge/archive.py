"""The .unmerge file: a whole checkpoint as a change to its base model."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import matrix
from .checkpoint import FLOATS, Base, Entry, TensorFile, locate

MAGIC = b"UNMERGE1"
LARGE = 64 << 20  # other files above this are left out, and named


class WrongBase(ValueError):
    pass


def _digest(data: np.ndarray) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _resized(base: np.ndarray, rows: int) -> np.ndarray:
    """Cut or pad the first axis: vocabularies are often resized."""
    if base.ndim == 0 or len(base) == rows:
        return base
    if len(base) > rows:
        return base[:rows]
    return np.concatenate([base, np.zeros((rows - len(base), *base.shape[1:]), base.dtype)])


def _pack_entry(e: Entry, base: Base, rounds: int, device: str) -> tuple[dict, bytes]:
    row = {"name": e.name}
    if e.dtype not in FLOATS or not e.data.size:
        return {**row, "mode": "plain"}, zlib.compress(e.data.tobytes(), 6)
    source = base.match(e)
    if source is None:
        zeros = np.zeros(e.shape, e.bits().dtype)
        p = matrix.pack_diff(zeros.ravel(), e.dtype, e.bits().ravel(), e.dtype)
        return {**row, "mode": "new"}, p.data
    old = source.bits()
    if e.shape:
        old = _resized(old, e.shape[0])
    p = matrix.pack(old, source.dtype, e.bits(), e.dtype, rounds, device)
    row |= {"mode": p.mode, "base": source.name, "digest": _digest(source.data)}
    return row | ({"info": p.info} if p.info else {}), p.data


def pack(
    base: str | Path,
    model: str | Path,
    out: str | Path,
    *,
    rounds: int = 16,
    device: str = "cpu",
    progress: Callable[[dict], None] | None = None,
) -> dict:
    """Write `out` such that base + out gives back the files of `model`, byte for byte.

    Covers the .safetensors files and every other file directly in the folder up to 64 MB. What
    was left out (larger files, subfolders) is listed under "skipped" in the result.
    """
    old = Base(base)
    root = locate(model)
    big, small, skipped = [root], [], []
    if root.is_dir():
        big = sorted(root.glob("*.safetensors"))
        for p in sorted(root.iterdir()):
            if p.name.startswith(".") or p in big:
                continue
            fits = p.is_file() and p.stat().st_size <= LARGE
            (small if fits else skipped).append(p)
    if not big:
        raise FileNotFoundError(f"no .safetensors in {root}")
    files = []
    at = len(MAGIC)
    out = Path(out)
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f:
        f.write(MAGIC)

        def put(data: bytes) -> list[int]:
            nonlocal at
            f.write(data)
            at += len(data)
            return [at - len(data), len(data)]

        for path in small:
            files.append({"name": path.name, "at": put(zlib.compress(path.read_bytes(), 9))})
        for path in big:
            t = TensorFile(path)
            rows = []
            for e in t.entries:
                row, data = _pack_entry(e, old, rounds, device)
                row |= {"at": put(data), "raw": int(e.data.size)}
                rows.append(row)
                if progress:
                    progress(row)
            files.append({"name": path.name, "at": put(zlib.compress(t.head, 9)), "tensors": rows})
        for spec, path in zip(files, [*small, *big], strict=True):
            spec |= {"sha256": _sha256(path), "size": path.stat().st_size}
        index = {"version": 1, "base": str(base), "files": files}
        index["skipped"] = [p.name for p in skipped]
        head = zlib.compress(json.dumps(index).encode(), 9)
        f.write(head + struct.pack("<Q", len(head)) + MAGIC)
    part.replace(out)
    return index


def read_index(path: str | Path) -> dict:
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not an .unmerge file")
        f.seek(-len(MAGIC) - 8, 2)
        tail = f.read()
        if tail[8:] != MAGIC:
            raise ValueError(f"{path} is cut short")
        n = struct.unpack("<Q", tail[:8])[0]
        f.seek(-len(MAGIC) - 8 - n, 2)
        return json.loads(zlib.decompress(f.read(n)))


def _unpack_entry(row: dict, dtype: str, shape: tuple, data: bytes, base: Base) -> bytes:
    if row["mode"] == "plain":
        return zlib.decompress(data)
    if row["mode"] == "new":
        zeros = np.zeros(shape, "<u4" if dtype == "F32" else "<u2")
        return matrix.unpack(matrix.Packed("diff", data), zeros, dtype, dtype).tobytes()
    source = base.tensors.get(row["base"])
    if source is None or _digest(source.data) != row["digest"]:
        raise WrongBase(f"{row['base']} is not the tensor this file was packed against")
    old = source.bits()
    if shape:
        old = _resized(old, shape[0])
    return matrix.unpack(matrix.Packed(row["mode"], data), old, source.dtype, dtype).tobytes()


def unpack(
    packed: str | Path, base: str | Path, out: str | Path, *, workers: int = 4
) -> list[Path]:
    """Rebuild the checkpoint in the folder `out` and check every file against its SHA-256."""
    index = read_index(packed)
    old = Base(base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blob = np.memmap(packed, np.uint8, "r")

    def data(at: list[int]) -> bytes:
        return blob[at[0] : at[0] + at[1]].tobytes()

    done = []
    for spec in index["files"]:
        name = Path(spec["name"]).name  # never write outside the folder
        part = out / (name + ".part")
        try:
            if _rebuild(spec, data, old, part, workers) != spec["sha256"]:
                raise ValueError("the rebuilt file does not match its SHA-256")
            done.append(part.replace(out / name))
        except WrongBase:
            raise
        except (ValueError, IndexError, KeyError, struct.error, zlib.error) as e:
            raise ValueError(f"{name}: {packed} is damaged ({e})") from e
        finally:
            part.unlink(missing_ok=True)
    return done


def _rebuild(
    spec: dict, data: Callable[[list[int]], bytes], base: Base, part: Path, workers: int
) -> str:
    """Write one file and return its SHA-256."""
    check = hashlib.sha256()
    with open(part, "wb") as f, ThreadPoolExecutor(workers) as pool:
        head = zlib.decompress(data(spec["at"]))
        f.write(head)
        check.update(head)
        if "tensors" not in spec:
            return check.hexdigest()
        shapes = json.loads(head[8:])
        rows = spec["tensors"]
        for i in range(0, len(rows), 2 * workers):  # a few at a time, to bound memory
            jobs = []
            for r in rows[i : i + 2 * workers]:
                v = shapes[r["name"]]
                at = data(r["at"])
                jobs.append(pool.submit(_unpack_entry, r, v["dtype"], tuple(v["shape"]), at, base))
            for job in jobs:
                chunk = job.result()
                f.write(chunk)
                check.update(chunk)
    return check.hexdigest()


def summary(index: dict) -> dict:
    """Sizes by how the tensors were stored."""
    modes: dict[str, dict] = {}
    ranks: dict[int, int] = {}
    for spec in index["files"]:
        for r in spec.get("tensors", []):
            m = modes.setdefault(r["mode"], {"tensors": 0, "raw": 0, "packed": 0})
            m["tensors"] += 1
            m["raw"] += r["raw"]
            m["packed"] += r["at"][1]
            if r["mode"] == "lowrank":
                ranks[r["info"]["rank"]] = ranks.get(r["info"]["rank"], 0) + 1
    raw = sum(s["size"] for s in index["files"])
    return {"raw": raw, "modes": modes, "ranks": dict(sorted(ranks.items()))}
