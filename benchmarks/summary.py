"""Prints every number quoted in the README from the raw results."""

import json
from pathlib import Path

import numpy as np

R = Path(__file__).parent / "results"
rows, low, read = [], 0, 0
print("Survey: is a random fine-tune a merged LoRA?")
for f in sorted(R.glob("survey2_*.json")):
    d = json.loads(f.read_text())
    k = sum("low" in (x["self_attn"]["kind"], x["mlp"]["kind"]) for x in d["read"])
    low, read = low + k, read + len(d["read"])
    print(f"  {d['base']:40s} {k:3d} of {len(d['read'])}")
print(f"  all {low} of {read} = {low / read:.0%}")
for f in sorted(R.glob("*.json")):
    d = json.loads(f.read_text())
    if "xor_zstd" in d:
        rows.append(d | {"best": min(d["xor_zstd"], d["ordered_diff"], d["zstd"])})
is_low = lambda d: d["modes"].get("lowrank", {}).get("raw", 0) > 0.2 * d["bytes"]  # noqa: E731
for title, pick in (
    ("merged LoRA", [d for d in rows if is_low(d)]),
    ("other", [d for d in rows if not is_low(d)]),
):
    print(f"\n{title}: {len(pick)} models, all identical {all(d['identical'] for d in pick)}")
    for d in pick:
        m = lambda x: f"{x / 1e6:.1f}"  # noqa: E731
        ranks = max(d["ranks"], key=d["ranks"].get) if d["ranks"] else "-"
        print(
            f"| {d['model']} | {ranks} | {d['bytes'] / 1e6:,.0f} | {m(d['zstd'])} | {m(d['xor_zstd'])} | {m(d['ordered_diff'])} | {m(d['packed'])} | {d['best'] / d['packed']:.1f}x | {d['bytes'] / d['packed']:.0f}x | pack {d['pack_s']:.0f} s, unpack {d['unpack_s']:.0f} s | svd {d.get('svd_over_fit')} wrong {d.get('wrong_svd')} -> {d.get('wrong_fit')} |"
        )
    if pick:
        r = [d["best"] / d["packed"] for d in pick]
        print(
            f"  best rival / ours: median {np.median(r):.1f}x, range {min(r):.1f} to {max(r):.1f}"
        )
        print(
            f"  raw / ours: median {np.median([d['bytes'] / d['packed'] for d in pick]):.0f}x; pack up to {max(d['pack_s'] for d in pick):.0f} s, unpack up to {max(d['unpack_s'] for d in pick):.0f} s"
        )
if (R / "truth.json").exists():
    print("\nRecovered against true update")
    for name, t in json.loads((R / "truth.json").read_text()).items():
        ok = [r for r in t if r["fit"] and r["svd"]]
        med = lambda k: np.median([r[k] for r in ok])  # noqa: E731, B023
        print(
            f"  {name}: true rank {t[0]['true_rank']}, found {sorted({r['rank'] for r in ok})}, {len(ok)} of {len(t)} matrices; relative error svd {med('svd'):.3%} fit {med('fit'):.3%} long fit {med('fit_long'):.3%}"
        )
if (R / "baguet_workload.json").exists():
    print("\n", json.loads((R / "baguet_workload.json").read_text()))
