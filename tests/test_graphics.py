"""Check the timed joke graphics against the same clock used for encoded frames."""

import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image, ImageChops
from pydantic import ValidationError
from scipy.io import wavfile

from jolt import engine, graphics
from jolt.model import FPS, RATE, Clip, Edit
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
    # Only the playback highlight changes once the badge has settled.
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


def test_envelope_excludes_sound_effects_and_tracks_silent_cuts(tmp_path, monkeypatch):
    src = tmp_path / "foreground.raw"
    silent = tmp_path / "muted.raw"
    samples = RATE // 2
    stereo = np.zeros((samples, 2), dtype="<f4")
    stereo[:, 1] = 0.1
    stereo.tofile(src)
    silent.touch()
    edit = Edit(
        clips=[Clip(file="a.mp4", duration=0.5), Clip(file="b.mp4", duration=0.5, mute=True)],
        output="out.mp4",
    )
    assert Renderer(tmp_path, edit, []).waveform is None
    insert = Overlay(kind="evidence", at=0.25, duration=0.5)
    edit.overlays = [insert]
    waveform = Renderer(tmp_path, edit, []).waveform
    # Deliberately mix a cue over the muted half. The waveform must only show the voice.
    cue = (samples, samples, 0, stereo, 1, False)
    monkeypatch.setattr(engine, "_cues", lambda *_: [cue])
    tracks = [(src, samples, 0), (silent, samples, 0)]
    pcm = engine._mix(edit, tmp_path, tracks, on_foreground=waveform.measure)
    assert np.fromfile(pcm, "<i2").reshape(-1, 2)[samples:, 1].max() > 1000
    bars = waveform.bars(insert)
    assert bars[:41] == pytest.approx([1.0] * 41)
    assert 0.5 < bars[41] < 1.0  # The mixer fades the last 5 ms of each clip.
    assert bars[42:] == [0.0] * 42
    assert len(waveform.bars(Overlay(kind="recording", at=0.7, duration=0.1))) == 84


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_encoded_waveform_matches_replacement_wav(tmp_path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=gray:s=320x180:r=30:d=2",
            "-c:v",
            "libx264",
            tmp_path / "in.mp4",
        ],
        check=True,
        timeout=30,
    )
    # Silence, then a tone, then silence. Its location changes sides between inserts.
    wave = np.zeros(2 * RATE, dtype="<i2")
    wave[RATE // 2 : 3 * RATE // 2] = 12000 * np.sin(2 * np.pi * 500 * np.arange(RATE) / RATE)
    wavfile.write(tmp_path / "voice.wav", RATE, wave)
    edit = Edit(
        clips=[Clip(file="in.mp4", duration=2)],
        output="evidence.mp4",
        width=320,
        height=320,
        soundtrack="voice.wav",
        overlays=[
            Overlay(kind="recording", at=0, duration=1),
            Overlay(kind="evidence", at=1, duration=1),
        ],
    )
    engine.render(tmp_path, edit)
    for second in [0, 1]:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(second + 0.3),
                "-i",
                tmp_path / edit.output,
                "-frames:v",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            ],
            timeout=30,
        )
        # Inspect a stripe above the waveform baseline and below the title.
        stripe = np.frombuffer(raw, dtype=np.uint8).reshape(320, 320)[127:135]
        sides = (stripe[:, 44:144], stripe[:, 176:276])
        assert sides[second].mean() < 35
        assert sides[1 - second].mean() > 55
