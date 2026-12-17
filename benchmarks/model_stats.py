"""Paired inference on clips with three labelled events and at most three predictions."""

from collections import defaultdict
from itertools import permutations
from statistics import median
from typing import NamedTuple

import numpy as np

TOLERANCES_MS = (100, 250, 500, 1000)
PRIMARY_MS = 500
K = 3


class _Clip(NamedTuple):
    picks: int
    errors: dict[int, tuple[int, ...]]
    area: int


def _score(truth, picks):
    """Maximize matches, then minimize total absolute error, independently at each radius.

    Every partial match extends to an injection because there are at most K picks.
    Sorting distances gives a deterministic tie-break independent of input order.
    """
    choices = [
        tuple(sorted(abs(p - t) for p, t in zip(picks, targets, strict=True)))
        for targets in permutations(truth, len(picks))
    ]
    errors = {}
    for radius in TOLERANCES_MS:
        valid = (tuple(d for d in option if d <= radius) for option in choices)
        errors[radius] = min(valid, key=lambda ds: (-len(ds), sum(ds), ds))

    # The kth hit first becomes possible at the smallest kth distance over all
    # assignments. Sum its exact step area over [0, 1000] ms. Missing picks add zero.
    area = sum(max(0, 1000 - min(column)) for column in zip(*choices, strict=True))
    return _Clip(len(picks), errors, area)


def _metrics(clips):
    labels = K * len(clips)
    picks = sum(c.picks for c in clips)
    curve = {}
    for radius in TOLERANCES_MS:
        errors = [error for c in clips for error in c.errors[radius]]
        hits = len(errors)
        curve[str(radius)] = {
            "hits": hits,
            "labels": labels,
            "picks": picks,
            "recall": hits / labels,
            "precision": hits / picks if picks else None,
            "median_error_ms": median(errors) if errors else None,
        }
    complete = sum(len(c.errors[PRIMARY_MS]) == K for c in clips)
    return {
        **curve[str(PRIMARY_MS)],
        "by_tolerance": curve,
        "all_three": complete,
        "all_three_rate": complete / len(clips),
        "auc_1000": sum(c.area for c in clips) / (1000 * labels),
    }


def _sign_flip(differences):
    """Two-sided exact p under independent exchange of paired model labels within clips.

    Under this null, conditional on magnitudes, each nonzero difference has a fair
    sign. Count the full distribution of signed sums with Python integer weights.
    """
    observed = abs(sum(differences))
    ways = {0: 1}
    for d in differences:
        if not d:
            continue
        updated = defaultdict(int)
        for total, count in ways.items():
            updated[total + d] += count
            updated[total - d] += count
        ways = updated
    return sum(n for s, n in ways.items() if abs(s) >= observed) / sum(ways.values())


def _interval(samples, labels):
    return (np.percentile(samples, [2.5, 97.5]) / labels).tolist()


def _measure(rows):
    """Validate clip pairing and compute the observed curves without resampling."""
    if not rows:
        raise ValueError("Provide at least one clip")
    names = list(rows[0]["picks_ms"])
    rows = sorted(rows, key=lambda row: (row["group"], row["index"]))
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        group = row["group"]
        if groups[group] and row["index"] == rows[i - 1]["index"]:
            raise ValueError("Duplicate clip within a group")
        groups[group].append(i)
        picks = row["picks_ms"]
        if picks.keys() != rows[0]["picks_ms"].keys():
            raise ValueError("Every clip must contain the same models")
        if len(row["truth_ms"]) != K or any(len(times) > K for times in picks.values()):
            raise ValueError("Expected three labels and at most three picks per model")
        for times in (row["truth_ms"], *picks.values()):
            if any(type(t) is not int or t < 0 for t in times):
                raise ValueError("Expected nonnegative integer milliseconds")

    models = {}
    hits = np.empty((len(rows), len(names)), dtype=np.int64)
    for j, name in enumerate(names):
        clips = [_score(row["truth_ms"], row["picks_ms"][name]) for row in rows]
        hits[:, j] = [len(c.errors[PRIMARY_MS]) for c in clips]
        models[name] = _metrics(clips)
        models[name]["by_group"] = {
            group: _metrics([clips[i] for i in indices]) for group, indices in groups.items()
        }

    return models, hits, groups


def curves(rows):
    """Descriptive results only, for the exploratory gain change."""
    return _measure(rows)[0]


def summarize(rows, reference="jolt rapid", seed=917, draws=10000):
    """Report recall and precision at four radii. All inference uses 500 ms.

    Bootstrap independent clips within each group, holding observed group sizes
    fixed. Share each draw across models and all three labels. Percentile intervals
    are marginal, and degenerate for one clip per group. Differences and wins favor
    the reference. Holm adjusts all reference comparisons as a single family.
    """
    if draws < 1:
        raise ValueError("Provide at least one bootstrap draw")
    models, hits, groups = _measure(rows)
    names = list(models)
    if reference not in names:
        raise ValueError(f"Missing reference model: {reference}")

    # Multinomial multiplicities resample each stratum with replacement without
    # materializing a draws x clips x models array of repeated observations.
    rng = np.random.default_rng(seed)
    bootstrap = np.zeros((draws, len(names)), dtype=np.int64)
    for indices in groups.values():
        n = len(indices)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        bootstrap += weights @ hits[indices]

    labels = K * len(rows)
    ref = names.index(reference)
    comparisons = {}
    for j, name in enumerate(names):
        models[name]["recall_ci95"] = _interval(bootstrap[:, j], labels)
        if j == ref:
            continue
        diff = hits[:, ref] - hits[:, j]
        comparisons[name] = {
            "delta": int(diff.sum()) / labels,
            "delta_ci95": _interval(bootstrap[:, ref] - bootstrap[:, j], labels),
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
            "p_exact": _sign_flip(diff.tolist()),
        }

    adjusted = 0.0
    for rank, result in enumerate(sorted(comparisons.values(), key=lambda r: r["p_exact"])):
        adjusted = max(adjusted, (len(comparisons) - rank) * result["p_exact"])
        result["p_holm"] = min(1.0, adjusted)
    return {
        "reference": reference,
        "seed": seed,
        "draws": draws,
        "clips": len(rows),
        "labels": labels,
        "models": models,
        "comparisons": comparisons,
    }
