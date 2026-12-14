"""Synthetic split-channel fixtures allow independent measurements of each stem."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.io import wavfile

from jolt import engine, score
from jolt.audit import Span, audit
from jolt.model import RATE, Clip, Cue, Edit


@pytest.fixture
def root(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    # Constant-level square waves at a safe level keep expected ratios exact.
    wave = np.zeros((2 * RATE, 2), dtype=np.int16)
    wave[:, 0] = np.where(np.arange(2 * RATE) % 48 < 24, 4096, -4096)
    wavfile.write(tmp_path / "left.wav", RATE, wave)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=160x160:r=30:d=2",
            "-i",
            tmp_path / "left.wav",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            tmp_path / "test.mov",
        ],
        check=True,
    )

    def generate(folder):
        wavfile.write(folder / "loop.wav", RATE, wave[:, ::-1])

    monkeypatch.setattr(score, "generate", generate)
    return tmp_path


def test_window_ratios_and_threshold(root):
    # 18 quiet windows, 2 loud ones. A second in-phase overlay adds 6.02 dB.
    edit = Edit(
        clips=[Clip(file="test.mov", duration=1)],
        output="out.mp4",
        cues=[
            Cue(sound="loop", at=0, gain_db=-18, duck=False),
            Cue(sound="loop", at=0.46, gain_db=-18, duck=False),
        ],
    )
    span = Span(start=0.1, end=0.5, label="line", annotation="extra metadata")
    report = audit(root, edit, [span])
    json.dumps(report, allow_nan=False)
    assert not (root / edit.output).exists()
    assert report["threshold_db"] == -12
    assert report["window_ms"] == 20
    item = report["regions"][0]
    assert item["label"] == "line"
    assert item["windows"] == item["active_windows"] == 20
    assert item["max_ratio_db"] == pytest.approx(-11.9794, abs=0.0001)
    # The initial fade reduces the first overlapping window to below the limit.
    assert item["fraction_above_threshold"] == 1 / 20
    assert item["peak_time"] == pytest.approx(0.48)
    assert item["suggestions"] and "1 dB" in item["suggestions"][0]
    assert item["p95_ratio_db"] < item["max_ratio_db"]


def test_real_stems_match_mixed_pcm_across_cuts(root, tmp_path_factory):
    # Compare the audit to the actual mix file, independently dividing the two
    # channels into 20 ms windows. The window grid crosses both a cut and a
    # one-second block boundary and has a short final window.
    edit = Edit(
        output="out.mp4",
        clips=[
            Clip(file="test.mov", duration=1.1),
            Clip(file="test.mov", duration=0.5, gain_db=-6),
        ],
        cues=[
            Cue(sound="loop", at=0.25, offset=1.9, duration=1.3, gain_db=-6),
            Cue(sound="loop", at=1.22, duration=0.15, gain_db=-18, duck=False),
        ],
    )
    span = Span(start=0.903, end=1.457)
    item = audit(root, edit, [span])["regions"][0]
    temp = tmp_path_factory.mktemp("pcm")
    tracks = engine._tracks(edit, temp, *engine._inputs(root.resolve(), edit))
    audio = np.fromfile(engine._mix(edit, temp, tracks), "<i2").reshape(-1, 2)
    audio = audio[round(span.start * RATE) : round(span.end * RATE)].astype(float)
    rms = np.array(
        [np.sqrt(np.mean(audio[i : i + 960] ** 2, axis=0)) for i in range(0, len(audio), 960)]
    )
    ratios = 20 * np.log10(rms[:, 1] / rms[:, 0])
    assert item["active_windows"] == len(ratios) == 28
    assert item["max_ratio_db"] == pytest.approx(max(ratios), abs=0.025)
    assert item["p95_ratio_db"] == pytest.approx(np.percentile(ratios, 95), abs=0.025)
    assert item["fraction_above_threshold"] == pytest.approx(np.mean(ratios > -12))


def test_mutes_replacement_gate_and_silent_cues(root):
    edit = Edit(
        output="out.mp4",
        clips=[Clip(file="test.mov", duration=1, mute=True)],
        cues=[Cue(sound="loop", at=0, gain_db=-6, duck=False)],
    )
    spans = [Span(start=0.1, end=0.9), Span(start=0.2, end=0.45)]
    item = audit(root, edit, spans)["regions"][0]
    assert item["active_windows"] == 0
    assert item["max_ratio_db"] is item["p95_ratio_db"] is item["fraction_above_threshold"] is None
    assert item["suggestions"]
    # A WAV replacement overrides muted clips. Its silent tail must not inflate
    # the denominator when computing the fraction of exposed windows.
    _, voice = wavfile.read(root / "left.wav")
    voice[RATE // 2 :] = 1
    wavfile.write(root / "left.wav", RATE, voice)
    edit.soundtrack = "left.wav"
    first, second = audit(root, edit, spans)["regions"]
    assert first["active_windows"] == 20
    assert second["active_windows"] == 13
    assert first["fraction_above_threshold"] == 1
    assert first["max_ratio_db"] == pytest.approx(-6, abs=0.001)
    edit.cues = []
    report = audit(root, edit, spans)
    item = report["regions"][0]
    assert item["p95_ratio_db"] == item["max_ratio_db"] == report["ratio_floor_db"]
    assert item["fraction_above_threshold"] == 0
    assert item["peak_time"] is None
    assert item["suggestions"] == []
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 0.5), (1, 1), (0, 1e-8), (0, float("nan"))])
def test_invalid_spans(start, end):
    with pytest.raises(ValidationError):
        Span(start=start, end=end)


def test_boundaries_checked_before_decoding(tmp_path):
    edit = Edit(output="out.mp4", clips=[Clip(file="test.mov", duration=1)])
    with pytest.raises(ValueError, match="outside"):
        audit(tmp_path, edit, [Span(start=0.1, end=1.1)])
    with pytest.raises(ValueError, match="protected spans"):
        audit(tmp_path, edit, [])


def test_repair_actual_stems_render_and_idempotence(root):
    from jolt.repair import repair

    edit = Edit(
        clips=[Clip(file="test.mov", duration=2)],
        cues=[Cue(sound="loop", at=0, duck=False, gain_db=-2)],
        output="fixed.mp4",
        width=160,
        height=160,
    )
    spans = [Span(start=0.73, end=1.11), Span(start=0.95, end=1.30)]
    result = repair(root, edit, spans)
    assert not edit.dips
    assert result["added_dips"] == 2
    assert result["unresolved_indices"] == []
    assert result["before"]["regions"][0]["fraction_above_threshold"] == 1
    assert result["after"]["regions"][0]["max_ratio_db"] == pytest.approx(-12.5, abs=0.11)
    updated = Edit.model_validate(result["edit"])
    assert repair(root, updated, spans)["added_dips"] == 0
    engine.render(root, updated)
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(root / "fixed.mp4"), "-f", "f32le", "-"]
    )
    pcm = np.frombuffer(raw, "<f4").reshape(-1, 2)

    def rms(t):
        x = pcm[round(RATE * t) : round(RATE * (t + 0.14))]
        return np.sqrt(np.mean(x * x, axis=0))

    assert rms(0.91)[1] < 0.36 * rms(0.25)[1]
    assert rms(1.60)[1] == pytest.approx(rms(0.25)[1], rel=0.05)
    assert rms(0.91)[0] == pytest.approx(rms(0.25)[0], rel=0.05)


def test_dip_boundaries_and_smoothing():
    from jolt.model import Dip

    with pytest.raises(ValueError):
        Dip(start=1, end=1, depth_db=15)
    with pytest.raises(ValueError):
        Edit(
            clips=[Clip(file="1.mp4", duration=0.9)],
            output="1.mp4",
            dips=[Dip(start=0, end=1, depth_db=9)],
        )
    x = np.ones((2 * RATE, 2), np.float32)
    dips = [Dip(start=1, end=1.1, depth_db=20), Dip(start=1.05, end=1.2, depth_db=12)]
    engine._protect(x[:RATE], 0, dips)
    engine._protect(x[RATE:], RATE, dips)
    assert abs(x[RATE - 1, 0] - x[RATE, 0]) < 0.001
    assert np.allclose(x[48000:52800], 0.1)
    assert np.all(x[:44000] == 1)
    assert np.all(x[int(1.4 * RATE) :] == 1)
