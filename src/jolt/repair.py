"""Build a reversible cue-only gain envelope from measured foreground levels."""

import math
from pathlib import Path

from .audit import Span, audit
from .model import Dip, Edit


def repair(root: Path, edit: Edit, anchors: list[Span]) -> dict:
    """Return a new, measured mix plan. The original edit and media stay untouched.

    Anchor times refer to the final cut. Keep any previous envelope. With
    overlapping spans the deepest reduction wins, so a new dip must account
    for existing attenuation at the peak. Use the deepest intersecting dip
    as a conservative upper bound and report any residual conflicts.
    """
    before = audit(root, edit, anchors)
    added = []
    for row in before["regions"]:
        peak = row["max_ratio_db"]
        if peak is None or peak <= before["threshold_db"]:
            continue
        depth = max(
            (
                d.depth_db
                for d in edit.dips
                if d.end + d.release > row["start"] and d.start - d.attack < row["end"]
            ),
            default=0,
        )
        # Compensate by half a dB beyond the worst measured window. A single
        # constant reduction per marked line avoids pumping between syllables.
        required = math.ceil(10 * (peak - before["threshold_db"] + depth + 0.5)) / 10
        added.append(Dip(start=row["start"], end=row["end"], depth_db=min(96, required)))
    updated = Edit.model_validate({**edit.model_dump(), "dips": [*edit.dips, *added]})
    after = audit(root, updated, anchors) if added else before
    unresolved = [i for i, row in enumerate(after["regions"]) if row["fraction_above_threshold"]]
    return {
        "anchors": [a.model_dump(exclude_none=True) for a in anchors],
        "edit": updated.model_dump(mode="json", exclude_none=True),
        "before": before,
        "after": after,
        "added_dips": len(added),
        "unresolved_indices": unresolved,
        "inactive_indices": [
            i for i, row in enumerate(after["regions"]) if not row["active_windows"]
        ],
    }
