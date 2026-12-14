"""Compare the real reel scanner with three controls on seeded audiovisual events."""

import argparse
import json
import platform
import subprocess
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.io import wavfile

from jolt import engine, reel, scan, scene

GROUPS = ("Clear", "Split", "Clutter", "Close pair")
METHODS = ("RMS", "Audio", "Picture", "Reel")
RATE, FPS, SECONDS = 16_000, 10, 36
K, TOLERANCE_MS = 3, 500
DRAWS = 10_000


def generate(root, seed, group, index):
    """Inject 600 ms targets at integer video ticks, independently of the detectors."""
    rng = np.random.default_rng([seed, GROUPS.index(group), index])
    targets = [int(rng.integers(lo, hi)) for lo, hi in [(40, 90), (145, 210), (260, 320)]]
    if group == "Close pair":
        targets[1] = targets[0] + int(rng.integers(15, 25))
    modes = ["av", "av", "av"]
    if group == "Split":
        modes = ["a", "v", "av"]
        rng.shuffle(modes)

    # A steady low tone, Gaussian background noise and a slightly flickering texture.
    t = np.arange(SECONDS * RATE) / RATE
    sound = 0.03 * np.sin(2 * np.pi * 220 * t) + rng.normal(0, 0.012, len(t))
    texture = rng.integers(15, 55, (90, 160), dtype=np.uint8)
    frames = texture + rng.integers(0, 6, (SECONDS * FPS, 1, 1), dtype=np.uint8)

    def tone(tick, seconds, level):
        n = round(seconds * RATE)
        start = tick * (RATE // FPS) - n // 2
        freq = rng.uniform(550, 2400)
        sound[start : start + n] += level * np.hanning(n) * np.sin(2 * np.pi * freq * t[:n])

    def patch(tick, brightness):
        frames[tick - 3 : tick + 3, 10:80, 15:145] += brightness

    for tick, mode in zip(targets, modes, strict=True):
        if "a" in mode:
            tone(tick, 0.6, rng.uniform(0.18, 0.38))
        if "v" in mode:
            patch(tick, int(rng.integers(100, 180)))

    # Four unrelated sounds and four independent picture changes per recording.
    slots = [i for i in range(10, 360, 20) if all(abs(i - t) >= 15 for t in targets)]
    for j, tick in enumerate(rng.choice(slots, 8, replace=False)):
        if j < 4:
            if group == "Clutter":
                tone(tick, 0.5, rng.uniform(0.14, 0.46))
            else:
                tone(tick, 0.04, rng.uniform(0.4, 0.84))
        else:
            patch(tick, int(rng.integers(75, 190) if group == "Clutter" else rng.integers(20, 75)))

    wavfile.write(root / "bed.wav", RATE, np.rint(sound * 32767).astype("<i2"))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "160x90",
            "-pix_fmt",
            "gray",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(root / "bed.wav"),
            "-c:a",
            "pcm_s16le",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(root / "trial.mov"),
        ],
        input=frames.tobytes(),
        check=True,
    )
    return [tick * 1000 // FPS for tick in targets]


def match(truth, picks):
    """Maximize one-to-one hits, then minimize total absolute offset. Inputs are ms."""

    def errors(assignment):
        distances = [abs(p - t) for p, t in zip(picks, assignment, strict=True)]
        return [d for d in distances if d <= TOLERANCE_MS]

    # With k <= number of labels, every partial matching extends to an injection.
    choices = map(errors, permutations(truth, len(picks)))
    return min(choices, key=lambda ds: (-len(ds), sum(ds)))


def trial(root, seed, group, index):
    truth = generate(root, seed, group, index)
    name = "trial.mov"
    draft = reel.assemble(root, reel.Brief(files=[name], target_seconds=12, shots=K, visual=True))
    if draft["notes"]:
        raise RuntimeError(draft["notes"])
    predictions = {
        "RMS": engine.moments(root, name, K),
        "Audio": scan.scan(root, name, K),
        "Picture": scene.changes(root, name, K),
        "Reel": draft["candidates"],
    }
    results = {}
    for method, candidates in predictions.items():
        picks = [round(p["time"] * 1000) for p in candidates]
        results[method] = {"picks_ms": picks, "errors_ms": match(truth, picks)}
    return {"group": group, "index": index, "truth_ms": truth, "results": results}


def summarize(trials, seed):
    rows = []
    for group in (*GROUPS, "All"):
        subset = [t for t in trials if group == "All" or group == t["group"]]
        for method in METHODS:
            results = [t["results"][method] for t in subset]
            errors = [e for r in results for e in r["errors_ms"]]
            picks = sum(len(r["picks_ms"]) for r in results)
            labels = len(subset) * K
            rows.append(
                {
                    "group": group,
                    "method": method,
                    "hits": len(errors),
                    "labels": labels,
                    "picks": picks,
                    "recall": len(errors) / labels,
                    "precision": len(errors) / picks if picks else None,
                    "median_error_ms": float(np.median(errors)) if errors else None,
                }
            )

    # Pair all methods on the same resampled clips. Preserve the four strata.
    rng = np.random.default_rng([seed, len(GROUPS)])
    n = len(trials) // len(GROUPS)
    if n < 2:
        return rows, None
    counts = np.array(
        [[len(t["results"][method]["errors_ms"]) for method in METHODS] for t in trials]
    )
    idx = rng.integers(n, size=(DRAWS, len(GROUPS), n)) + n * np.arange(len(GROUPS))[:, None]
    recalls = counts[idx].mean(axis=(1, 2)) / K
    difference = recalls[:, METHODS.index("Reel")] - recalls[:, METHODS.index("RMS")]
    return rows, np.percentile(difference, [2.5, 97.5]).tolist()


def report(data):
    print(data["versions"])
    print(
        f"Seed {data['seed']}, {len(data['trials'])} clips, {data['bootstrap_draws']} bootstrap draws"
    )
    print("| Group | RMS | Audio | Picture | Reel |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for group in (*GROUPS, "All"):
        rows = [r for r in data["summary"] if r["group"] == group]
        print(f"| {group} | " + " | ".join(f"{r['hits']}/{r['labels']}" for r in rows) + " |")
    print()
    print("| Method | Recall@3 | Precision | Median error |")
    print("| --- | ---: | ---: | ---: |")
    rows = [r for r in data["summary"] if r["group"] == "All"]
    for row in rows:
        precision = f"{row['precision']:.1%}" if row["picks"] else "n/a"
        median = f"{row['median_error_ms']:g} ms" if row["hits"] else "n/a"
        print(f"| {row['method']} | {row['recall']:.1%} | {precision} | {median} |")
    if data["paired_delta_95"] is None:
        print("Smoke run only. Use the full set to estimate uncertainty.")
        return
    difference = rows[-1]["recall"] - rows[0]["recall"]
    lo, hi = data["paired_delta_95"]
    print(f"Reel minus RMS: {100 * difference:+.1f} pp, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One recording per group")
    parser.add_argument("--json", action="store_true", help="Include every label, pick and match")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    ffmpeg = subprocess.check_output(["ffmpeg", "-version"], text=True).split()[2]
    with TemporaryDirectory() as folder:
        trials = [
            trial(Path(folder), args.seed, group, i)
            for group in GROUPS
            for i in range(1 if args.smoke else 10)
        ]
    summary, ci = summarize(trials, args.seed)
    data = {
        "seed": args.seed,
        "k": K,
        "tolerance_ms": TOLERANCE_MS,
        "bootstrap_draws": DRAWS if ci else 0,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "ffmpeg": ffmpeg,
        },
        "trials": trials,
        "summary": summary,
        "paired_delta_95": ci,
    }
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        report(data)
