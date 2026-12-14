"""Compare the two spacing policies on the same seeded synthetic recordings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from retrieval import DRAWS, GROUPS, K, generate, match

from jolt import reel


def evaluate(root, seed, n):
    rows = []
    for group in GROUPS:
        for i in range(n):
            truth = generate(root, seed, group, i)
            row = {"group": group, "index": i, "truth_ms": truth}
            for rapid, mode in [(False, "default"), (True, "rapid")]:
                brief = reel.Brief(
                    files=["trial.mov"], target_seconds=12, shots=K, visual=True, rapid=rapid
                )
                draft = reel.assemble(root, brief)
                if draft["notes"] or draft["duration"] > 12:
                    raise RuntimeError(f"Unexpected draft for {group} {i}: {draft['notes']}")
                picks = [round(p["time"] * 1000) for p in draft["candidates"]]
                row[mode] = {"picks_ms": picks, "hits": len(match(truth, picks))}
            rows.append(row)
    return rows


def report(rows, seed, n):
    print("| Group | Default | Rapid |")
    print("| --- | ---: | ---: |")
    for name in (*GROUPS, "All"):
        group = [r for r in rows if name == "All" or r["group"] == name]
        counts = [sum(r[key]["hits"] for r in group) for key in ("default", "rapid")]
        total = K * len(group)
        print(f"| {name} | {counts[0]}/{total} | {counts[1]}/{total} |")
    if n > 1:
        delta = np.array([r["rapid"]["hits"] - r["default"]["hits"] for r in rows]) * (100 / K)
        rng = np.random.default_rng([seed, len(rows)])
        idx = rng.integers(n, size=(DRAWS, len(GROUPS), n)) + n * np.arange(len(GROUPS))[:, None]
        lo, hi = np.percentile(delta[idx].mean(axis=(1, 2)), [2.5, 97.5])
        print(f"Paired recall change {delta.mean():+.2f} pp (95% CI {lo:+.2f}, {hi:+.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=93171)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    n = 1 if args.smoke else 10
    with TemporaryDirectory() as folder:
        rows = evaluate(Path(folder), args.seed, n)
    if args.json:
        print(json.dumps({"seed": args.seed, "trials": rows}))
    else:
        report(rows, args.seed, n)
