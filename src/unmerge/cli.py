"""Store a fine-tuned model as a small file that rebuilds it bit for bit from its base."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import adapter, archive


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.2f} GB"


def _report(path: str, index: dict) -> str:
    s = archive.summary(index)
    n = Path(path).stat().st_size
    lines = [f"{path}: {_size(s['raw'])} -> {_size(n)} ({s['raw'] / n:.1f}x smaller)"]
    words = {
        "same": "unchanged",
        "lowrank": "low-rank change",
        "diff": "other change",
        "new": "not in the base",
        "plain": "not floating point",
    }
    for mode, m in s["modes"].items():
        sizes = f"{_size(m['raw'])} -> {_size(m['packed'])}"
        lines.append(f"  {m['tensors']:5d} tensors {words[mode]:18s} {sizes}")
    if s["ranks"]:
        lines.append("  ranks: " + ", ".join(f"{k} ({v}x)" for k, v in s["ranks"].items()))
    if index.get("skipped"):
        lines.append("  left out: " + ", ".join(index["skipped"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="unmerge", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("pack", help="write MODEL as a change to BASE")
    s.add_argument("base", help="folder, .safetensors file or Hub id")
    s.add_argument("model", help="the fine-tuned model, same forms")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--rounds", type=int, default=16, help="fitting effort, 0 is plain SVD")
    s.add_argument("--device", default="cpu", help="cpu, cuda or mps, for the fit")
    s = sub.add_parser("unpack", help="rebuild the model from BASE and check it")
    s.add_argument("file")
    s.add_argument("base")
    s.add_argument("-o", "--out", required=True)
    s = sub.add_parser("adapter", help="write the recovered update as a PEFT LoRA adapter")
    s.add_argument("file")
    s.add_argument("-o", "--out", required=True)
    s = sub.add_parser("show", help="what is in a packed file")
    s.add_argument("file")
    args = p.parse_args(argv)
    start = time.time()
    try:
        if args.command == "pack":

            def tick(row: dict) -> None:
                if sys.stderr.isatty():
                    print(f"\r\033[K{row['name']} {row['mode']}", end="", file=sys.stderr)

            index = archive.pack(
                args.base,
                args.model,
                args.out,
                rounds=args.rounds,
                device=args.device,
                progress=tick,
            )
            if sys.stderr.isatty():
                print("\r\033[K", end="", file=sys.stderr)
            print(_report(args.out, index))
            print(f"  packed in {time.time() - start:.0f} s")
        elif args.command == "unpack":
            files = archive.unpack(args.file, args.base, args.out)
            print(f"{len(files)} files rebuilt and verified in {time.time() - start:.0f} s")
        elif args.command == "adapter":
            r = adapter.export(args.file, args.out)
            print(f"{r['modules']} modules, ranks {r['ranks']}")
            if r["left_out"]:
                print(
                    f"warning: {len(r['left_out'])} changed tensors do not fit in a LoRA, "
                    f"for example {r['left_out'][0]}"
                )
        else:
            print(_report(args.file, archive.read_index(args.file)))
    except (OSError, ValueError) as e:
        print(f"unmerge: {e}", file=sys.stderr)
        return 1
    return 0
