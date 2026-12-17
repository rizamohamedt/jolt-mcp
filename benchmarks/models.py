"""Timed audiovisual retrieval on disjoint synthetic clips. Run from the repository root."""

import argparse
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import sklearn
from model_stats import curves, summarize
from retrieval import FPS, GROUPS, RATE, SECONDS, K, generate
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from jolt import engine, reel, scene

TRAIN_SEED, TEST_SEED, MODEL_SEED = 301211, 721297, 1643
TICK_MS = 1000 // FPS
TICKS = SECONDS * FPS
TIMES = np.arange(TICKS) * TICK_MS
HALO = 5


def decode(video, *args):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(video),
            "-filter_threads",
            "1",
            *args,
            "pipe:1",
        ],
        timeout=30,
    )


def features(video):
    """Two 10 Hz traces and ±0.5 s of context. Neither file identity nor time is a feature."""
    pcm = decode(video, "-map", "0:a:0", "-ar", str(RATE), "-ac", "1", "-f", "f32le")
    audio = np.frombuffer(pcm, "<f4").reshape(TICKS, RATE // FPS)
    db = 10 * np.log10(1e-10 + np.mean(audio**2, axis=1))
    raw = decode(
        video,
        "-map",
        "0:v:0",
        "-vf",
        "scale=64:36:flags=area",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
    )
    images = np.frombuffer(raw, np.uint8).reshape(TICKS, 36, 64).astype(float)
    change = np.abs(np.diff(images, axis=0, prepend=images[:1])).mean(axis=(1, 2)) / 255
    x = np.column_stack((db, change))
    padded = np.pad(x, ((HALO, HALO), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * HALO + 1, axis=0).reshape(TICKS, -1)


def select(scores):
    """Descending scores, earlier tick wins ties. Suppress neighbours within 1.2 s."""
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        time = int(TIMES[i])
        if all(abs(time - t) >= 1200 for t in chosen):
            chosen.append(time)
            if len(chosen) == K:
                break
    return chosen


def trial(job):
    seed, group, index, quiet = job
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        truth = generate(root, seed, group, index)
        video = root / "trial.mov"
        if quiet:
            video = attenuate(video, root / "quiet.mov")
        x = features(video)
        if seed == TRAIN_SEED:
            return x, targets(truth)
        picks = detectors(video)
    return x, {"group": group, "index": index, "truth_ms": truth, "picks_ms": picks}


def targets(truth):
    return np.min(np.abs(TIMES[:, None] - truth), axis=1) <= 100


def attenuate(video, output):
    """Keep the video bitstream identical. Only attenuate the PCM track."""
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "pcm_s16le",
            "-af",
            "volume=-12dB",
            str(output),
        ],
        check=True,
        timeout=30,
    )
    return output


def detectors(video):
    root, name = video.parent, video.name
    picks = {
        "uniform": [6000, 18000, 30000],
        "rms": [round(c["time"] * 1000) for c in engine.moments(root, name, K)],
        "picture": [round(c["time"] * 1000) for c in scene.changes(root, name, K)],
    }
    for rapid, label in [(False, "jolt default"), (True, "jolt rapid")]:
        brief = reel.Brief(files=[name], target_seconds=12, shots=K, visual=True, rapid=rapid)
        draft = reel.assemble(root, brief)
        if draft["notes"] or draft["duration"] > 12:
            raise RuntimeError(f"{name}: unexpected draft {draft['notes']}")
        picks[label] = [round(c["time"] * 1000) for c in draft["candidates"]]
    return picks


def fit_models(x, y):
    models = {
        "logistic": make_pipeline(
            StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
        ),
        "extra trees": ExtraTreesClassifier(
            n_estimators=128,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=MODEL_SEED,
            n_jobs=1,
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16), batch_size=256, max_iter=150, random_state=MODEL_SEED
            ),
        ),
    }
    for model in models.values():
        model.fit(x, y)
    return models


def predict(models, inputs, rows):
    """Apply fixed model weights and the shared peak suppression rule to each clip."""
    features_test = np.concatenate(inputs)
    for name, model in models.items():
        scores = model.predict_proba(features_test)[:, 1].reshape(-1, TICKS)
        for row, values in zip(rows, scores, strict=True):
            row["picks_ms"][name] = select(values)


def versions():
    return {
        "python": platform.python_version(),
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).split()[2],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }


def run(n, workers):
    def jobs(seed, quiet=False):
        return [(seed, g, i, quiet) for g in GROUPS for i in range(n)]

    with ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(limits=1):
        train = list(pool.map(trial, jobs(TRAIN_SEED)))
        x, y = (np.concatenate(column) for column in zip(*train, strict=True))
        models = fit_models(x, y)

        def evaluate(quiet):
            inputs, rows = zip(*pool.map(trial, jobs(TEST_SEED, quiet)), strict=True)
            predict(models, inputs, rows)
            return rows

        rows = evaluate(False)
        attenuated = evaluate(True)
    return {
        "versions": versions(),
        "train_seed": TRAIN_SEED,
        "test_seed": TEST_SEED,
        "model_seed": MODEL_SEED,
        "train_clips": len(train),
        "train_ticks": len(y),
        "positive_ticks": int(y.sum()),
        "k": K,
        "test": rows,
        "attenuated": attenuated,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="two clips per stratum per split")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument(
        "--json", action="store_true", help="include all clip labels and predictions"
    )
    args = parser.parse_args()
    data = run(2 if args.smoke else 40, args.workers)
    data["summary"] = summarize(data["test"])
    # The gain intervention is exploratory. Keep inference on the primary condition only.
    data["quiet_models"] = curves(data["attenuated"])
    if args.json:
        print(json.dumps(data, allow_nan=False, indent=2))
    else:
        print("smoke test only" if args.smoke else "held-out results")
        print("model           hits    recall@3 ±500 ms   area 0–1 s   hits (−12 dB)")
        for name, stats in data["summary"]["models"].items():
            quiet = data["quiet_models"][name]["hits"]
            print(
                f"{name:14} {stats['hits']:5}      {stats['recall']:7.2%}         {stats['auc_1000']:.4f}           {quiet}"
            )


if __name__ == "__main__":
    main()
