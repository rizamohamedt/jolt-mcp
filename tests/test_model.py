import pytest
from pydantic import ValidationError

from jolt.model import Cue, Edit, source


@pytest.mark.parametrize(
    "option",
    [
        {"output": "../movie.mp4"},
        {"output": "/absolute.mp4"},
        {"height": 323},
        {"width": 2160, "height": 2160},
        {"extra": 1},
        {"cues": [{"sound": "clock", "at": 0.5}]},
        {"cues": [{"sound": "clock", "at": float("nan")}]},
        {"clips": [{"file": "x.mp4", "duration": 10, "start": -1}]},
        {"clips": [{"file": "x.mp4", "duration": 5}] * 121},
    ],
)
def test_invalid_edits(option):
    with pytest.raises(ValidationError):
        Edit.model_validate(
            {"clips": [{"file": "x.mp4", "duration": 0.5}], "output": "movie.mp4", **option}
        )


def test_repetition():
    assert Cue(sound="loop", duration=60, at=0).duration == 60
    with pytest.raises(ValidationError):
        Cue(sound="slam", duration=60, at=0)


def test_source_boundary(tmp_path):
    root = tmp_path / "media"
    root.mkdir()
    f = tmp_path / "example.mp4"
    f.touch()
    (root / "outside.mp4").symlink_to(f)
    for path in ("../example.mp4", "https://example.org/example.mp4", str(f), "outside.mp4"):
        with pytest.raises(ValueError):
            source(root, path)
