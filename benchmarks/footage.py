"""Three speech starts per film, with paired gain and synthetic transfer controls."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ava import BASE, SHA256, movie, prepare
from model_stats import curves, summarize
from models import (
    GROUPS,
    MODEL_SEED,
    TRAIN_SEED,
    K,
    attenuate,
    detectors,
    features,
    fit_models,
    predict,
    targets,
    trial,
    versions,
)
from speech_compare import model_info, previous
from threadpoolctl import threadpool_limits

from jolt import reel, speech

REFERENCE = "jolt speech"


def speech_picks(video):
    brief = reel.Brief(
        files=[video.name], target_seconds=12, shots=K, rapid=True, speech_starts=True
    )
    try:
        draft = reel.assemble(video.parent, brief)
    except reel.NoSpeechStarts:
        return [], []
    if draft["notes"] or draft["duration"] > 12:
        raise RuntimeError(f"{video.name}: unexpected draft {draft['notes']}")
    selected = [round(c["time"] * 1000) for c in draft["candidates"]]
    alternatives = [round(c["time"] * 1000) for c in draft["alternatives"]]
    return selected, selected + alternatives


def run(root, workers, save_features=None, *, fresh=False):
    clips = prepare(root, workers, fresh=fresh)
    train = [c for c in clips if c["split"] == "train"]
    test = [c for c in clips if c["split"] == "test"]

    def observe(row, quiet):
        with TemporaryDirectory() as tmp:
            source = movie(root, row)
            video = attenuate(source, Path(tmp) / "quiet.mov") if quiet else source
            picks = detectors(video)
            record = {**row, "picks_ms": picks}
            if fresh:
                picks["speech v1"] = previous(video)
                picks[REFERENCE], record["review_ms"] = speech_picks(video)
            else:
                picks[REFERENCE] = previous(video)
            return features(video), record

    def checksum(row):
        with movie(root, row).open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    with ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(limits=1):
        for row, sha in zip(clips, pool.map(checksum, clips), strict=True):
            row["clip_sha256"] = sha
        x = np.concatenate(list(pool.map(lambda row: features(movie(root, row)), train)))
        y = np.concatenate([targets(row["truth_ms"]) for row in train])
        fitted = fit_models(x, y)
        measurements = {"train": x, "targets": y}

        # Rebuild the original synthetic training set in its original order.
        jobs = [(TRAIN_SEED, group, i, False) for group in GROUPS for i in range(40)]
        synth_x, synth_y = zip(*pool.map(trial, jobs), strict=True)
        frozen = fit_models(np.concatenate(synth_x), np.concatenate(synth_y))

        def evaluate(quiet):
            inputs, rows = zip(*pool.map(lambda row: observe(row, quiet), test), strict=True)
            if save_features:
                measurements["quiet" if quiet else "test"] = np.stack(inputs)
            predict(fitted, inputs, rows)
            transfer = [{**row, "picks_ms": {}} for row in test]
            predict(frozen, inputs, transfer)
            return rows, transfer

        original, transfer = evaluate(False)
        attenuated, transfer_quiet = evaluate(True)

    if save_features:
        np.savez_compressed(save_features, **measurements)

    return {
        "dataset": "AVA-Speech v1.0",
        "annotations": f"{BASE}/annotations/",
        "annotation_sha256": SHA256,
        "attribution": "AVA-Speech labels © Google Inc., CC BY 4.0. Derived onset times.",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "versions": {
            **versions(),
            "onnxruntime": version("onnxruntime"),
            "silero-vad": speech.MODEL_VERSION,
        },
        **(
            model_info()
            if fresh
            else {"vad_sha256": hashlib.sha256(speech.MODEL.read_bytes()).hexdigest()}
        ),
        "windows": "disjoint" if fresh else "original",
        "model_seed": MODEL_SEED,
        "transfer_seed": TRAIN_SEED,
        "train_clips": len(train),
        "train_ticks": len(y),
        "positive_ticks": int(y.sum()),
        "k": K,
        "train": train,
        "test": original,
        "attenuated": attenuated,
        "transfer": transfer,
        "transfer_attenuated": transfer_quiet,
        "summary": summarize(original, reference=REFERENCE),
        "quiet_models": curves(attenuated),
        "transfer_models": curves(transfer),
        "transfer_quiet_models": curves(transfer_quiet),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh", action="store_true", help="use disjoint scenes and compare both speech detectors"
    )
    parser.add_argument("--cache", type=Path, required=True, help="directory for AVA excerpts")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--json", action="store_true", help="save all predictions to stdout")
    parser.add_argument(
        "--save-features", type=Path, help="save numeric features as npz for offline refitting"
    )
    args = parser.parse_args()
    data = run(args.cache.resolve(), args.workers, args.save_features, fresh=args.fresh)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("method           hits    recall ±500 ms   hits at −12 dB    synthetic fit")
    for name, result in data["summary"]["models"].items():
        transfer = data["transfer_models"].get(name, {}).get("hits", "–")
        quiet = data["quiet_models"][name]["hits"]
        print(
            f"{name:14}  {result['hits']:4}      {result['recall']:7.2%}           {quiet:4}              {transfer}"
        )


if __name__ == "__main__":
    main()
