"""Check the timed joke graphics against the same clock used for encoded frames."""

import pytest
from PIL import Image, ImageChops
from pydantic import ValidationError

from jolt import graphics
from jolt.model import FPS, Clip, Edit
from jolt.paint import Renderer
from jolt.style import Look, Overlay


def frames(root, layers, size=(320, 320), title=""):
    w, h = size
    path = root / "scene.mp4"
    edit = Edit(
        clips=[Clip(file=path.name, duration=5)],
        output="final.mp4",
        overlays=layers,
        look=Look(title=title, captions=False),
        width=w,
        height=h,
    )
    renderer = Renderer(root, edit, [path])

    def compose(frame):
        renderer.frame = frame
        pic = Image.new("RGB", (w, h), "#345678")
        return renderer.compose(pic, path, frame / FPS)

    return compose


@pytest.mark.parametrize(
    "kind",
    ["stopwatch", "speedometer", "tally", "vote", "interval", "recording", "deadline", "evidence"],
)
def test_layer_animates_and_stops_on_cut(tmp_path, kind):
    frame = frames(tmp_path, [Overlay(kind=kind, at=0.5, duration=3)])
    first, last = frame(15), frame(104)
    assert first != last
    assert first != frame(14)
    assert last != frame(105)
    assert frame(14) == frame(105)
    assert frame(104) == last


@pytest.mark.parametrize("size", [(180, 320), (320, 320), (320, 180)])
def test_inserts_keep_caption_lane_and_hide_duplicate_badges(tmp_path, size):
    w, h = size
    caption = Overlay(kind="caption", at=0, duration=0.6, text="hear that?")
    replay = Overlay(kind="replay", at=0, duration=1)
    for kind in graphics.INSERTS:
        insert = Overlay(kind=kind, at=0, duration=1)
        plain = frames(tmp_path, [insert, caption], size)
        layered = frames(tmp_path, [insert, caption, replay], size, title="OPENING")
        assert plain(12) == layered(12)
        top = round(0.735 * h)
        assert plain(12).crop((0, top, w, h)).getbbox()
        assert len(plain(12).crop((0, top, w, h)).getcolors(65536)) > 1
        # The speech paused. The insert keeps its canvas and a clear lane.
        assert len(plain(22).crop((0, top, w, h)).getcolors(65536)) == 1


@pytest.fixture
def lettering(monkeypatch):
    seen = []
    draw = graphics._type

    def read(d, x, y, text, *args, **kwargs):
        seen.append(text)
        return draw(d, x, y, text, *args, **kwargs)

    monkeypatch.setattr(graphics, "_type", read)
    return seen


def test_timer_locks_at_interruption_not_next_frame(tmp_path, lettering):
    watch = Overlay(kind="stopwatch", at=0.5, duration=4, reveal=2.23, text="OVERTIME")
    frame = frames(tmp_path, [watch])
    frame(81)
    assert lettering == ["OVERTIME", "00:02.20"]
    lettering.clear()
    stopped = frame(82)
    assert lettering == ["CANCELLED", "00:02.23"]
    assert stopped == frame(134)


def test_vote_clocks_first_choice_at_the_dissent(tmp_path, lettering):
    vote = Overlay(
        kind="vote", text="Again? | Yep | Nope", at=0, duration=3, response=1.2, reveal=1.7
    )
    frame = frames(tmp_path, [vote])
    frame(35)
    assert lettering == ["AGAIN?", "Yep", "0", "Nope", "0"]
    frame(36)
    assert lettering[-4:] == ["Yep", "0", "Nope", "EVERYONE"]
    frame(51)
    assert lettering[-4:] == ["Yep", "1", "Nope", "ALL BUT ONE"]


def test_numeric_layers_keep_source_values(tmp_path, lettering):
    frames(tmp_path, [Overlay(kind="speedometer", text="km/h", at=0, duration=1, value=1250)])(20)
    assert lettering == ["1,250 km/h"]
    frames(tmp_path, [Overlay(kind="tally", at=0, duration=1, value=4, text="oh wow")])(18)
    assert lettering[-2:] == ["oh wow", "4×"]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("interval", "CANCELLED"),
        ("recording", "EXPORTED"),
        ("deadline", "SUBMITTED"),
    ],
)
def test_title_reveal(tmp_path, kind, expected, lettering):
    frame = frames(tmp_path, [Overlay(kind=kind, at=0, duration=2, reveal=1)])
    frame(29)
    assert expected not in lettering
    if kind == "deadline":
        assert "23:59:58" in lettering
    frame(30)
    assert expected in lettering
    if kind == "deadline":
        assert "23:59:59" in lettering


def test_replay_headline_and_progress(tmp_path, lettering):
    replay = Overlay(kind="evidence", text="1 VOTE FOUND", at=0, duration=3)
    frame = frames(tmp_path, [replay])
    before, after = frame(15), frame(72)
    assert lettering[:2] == ["INSTANT REPLAY", "1 VOTE FOUND"]
    # Only the decorative waveform changes once the badge has settled.
    _, top, _, bottom = ImageChops.difference(before, after).getbbox()
    assert top > 0.3 * before.height and bottom < 0.7 * before.height


@pytest.mark.parametrize(
    "fields",
    [
        {"kind": "vote", "text": "Q? | Yes"},
        {"kind": "vote", "text": "Q? | | No"},
        {"kind": "vote", "response": 0.7, "reveal": 0.5},
        {"kind": "interval", "response": 0.3},
        {"kind": "stopwatch", "reveal": 1},
        {"kind": "stopwatch", "reveal": -1},
        {"kind": "deadline", "reveal": float("nan")},
        {"kind": "tally", "reveal": 0.2},
        {"kind": "tally", "value": False},
        {"kind": "speedometer", "value": 0},
        {"kind": "evidence", "value": 1},
    ],
)
def test_reject_inconsistent_data(fields):
    with pytest.raises(ValidationError):
        Overlay(at=0, duration=1, **fields)
