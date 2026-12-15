"""Local transcription with a stand-in for the optional whisper.cpp installation."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from jolt import engine, semantic, transcribe

SRT = b"1\n00:00:00,100 --> 00:00:01,500\nPrivate dialogue\n\n"


@pytest.fixture
def media(tmp_path, monkeypatch):
    root = tmp_path / "media"
    takes = root / "takes"
    takes.mkdir(parents=True)
    (takes / "one.mp4").touch()
    model = tmp_path / "model file.bin"
    model.touch()
    monkeypatch.setenv("JOLT_WHISPER_MODEL", str(model))
    monkeypatch.setattr(transcribe.shutil, "which", lambda tool: tool)
    calls = []

    def probe(_, name):
        if name.endswith("bad.mp4"):
            raise ValueError("Unreadable")
        return {"width": 160, "duration": 5.0, "has_audio": not name.endswith("silent.mov")}

    def decode(tool, args):
        assert tool == "ffmpeg"
        assert args[:2] == ["-protocol_whitelist", "file,pipe"]
        assert args[args.index("-t") + 1] == "5.0"
        assert "pcm_s16le" in args and "16000" in args
        Path(args[-1]).touch()

    def whisper(args, **kwargs):
        assert args[:3] == ["whisper-cli", "-m", str(model)]
        assert kwargs["stdout"] == kwargs["stderr"] == kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["check"] and kwargs["timeout"] > 0
        assert "-osrt" in args
        calls.append(args)
        for arg in args:
            if arg.endswith(".wav"):
                assert Path(arg).is_file()
                Path(arg + ".srt").write_bytes(SRT)

    monkeypatch.setattr(engine, "probe", probe)
    monkeypatch.setattr(engine, "_run", decode)
    monkeypatch.setattr(subprocess, "run", whisper)
    return root, calls


def test_single_sidecar_is_searchable_and_private(media):
    root, calls = media
    report = transcribe.transcribe(root, "./takes/one.mp4", "en")
    assert report == {
        "file": "takes/one.mp4",
        "output": "takes/one.srt",
        "written": 1,
        "duration": 5,
    }
    assert calls[0][calls[0].index("-l") + 1] == "en"
    hits = semantic.search(root, {report["file"]: report["output"]}, "private")
    assert hits[0]["start"] == 0.1
    assert "Private" not in json.dumps(hits)
    assert not list(root.glob(".jolt-*"))
    with pytest.raises(FileExistsError):
        transcribe.transcribe(root, "takes/one.mp4")
    assert len(calls) == 1


def test_folder_shares_model_load_and_retries_only_missing_tracks(media, monkeypatch):
    root, calls = media
    takes = root / "takes"
    for name in ("two.webm", "old.m4v", "bad.mp4", "silent.mov", ".hidden.mp4", "audio.wav"):
        (takes / name).touch()
    (takes / "old.srt").write_bytes(b"Original")
    os.link(takes / "two.webm", takes / "z-copy.webm")
    result = transcribe.transcribe_folder(root, "takes")
    assert (result["scanned"], result["written"], result["seconds"]) == (6, 2, 10.0)
    assert [row["output"] for row in result["results"]] == ["takes/one.srt", "takes/two.srt"]
    assert {row["file"] for row in result["skipped"]} == {
        "takes/old.m4v",
        "takes/bad.mp4",
        "takes/silent.mov",
        "takes/z-copy.webm",
    }
    assert "Private" not in json.dumps(result)
    assert (takes / "old.srt").read_bytes() == b"Original"
    assert len(calls) == 1 and "auto" in calls[0]
    monkeypatch.delenv("JOLT_WHISPER_MODEL")
    assert transcribe.transcribe_folder(root, "takes")["written"] == 0
    assert len(calls) == 1


def test_folder_budget_grouping_and_conflicting_stems(media, monkeypatch):
    root, calls = media
    for name in ("two.mov", "three.mkv", "four.mp4", "shared.mp4", "shared.mov"):
        (root / "takes" / name).touch()
    monkeypatch.setattr(transcribe, "_MAX_SECONDS", 10)
    monkeypatch.setattr(transcribe, "_BATCH_SECONDS", 15)
    result = transcribe.transcribe_folder(root, "takes")
    assert len(calls) == 2
    assert result["seconds"] == 15
    assert result["written"] == 3 and len(result["skipped"]) == 3
    assert not (root / "takes/shared.srt").exists()


def test_source_links_and_existing_sidecars_are_never_followed(media):
    root, calls = media
    takes = root / "takes"
    outside = root.parent / "outside.srt"
    (takes / "one.srt").symlink_to(outside)
    (takes / "alias.mp4").symlink_to(takes / "one.mp4")
    (root / "alias").symlink_to(takes, target_is_directory=True)
    for bad in ("../one.mp4", str(takes / "one.mp4"), "alias/one.mp4", "takes/alias.mp4"):
        with pytest.raises(ValueError):
            transcribe.transcribe(root, bad)
    for bad in ("alias", "..", str(takes)):
        with pytest.raises(ValueError):
            transcribe.transcribe_folder(root, bad)
    with pytest.raises(FileExistsError):
        transcribe.transcribe(root, "takes/one.mp4")
    assert transcribe.transcribe_folder(root, "takes")["written"] == 0
    assert not calls and not outside.exists()


def test_concurrent_sidecar_creation_is_preserved(media, monkeypatch):
    root, _ = media
    dest = root / "takes/one.srt"

    def race(command, audio, seconds):
        dest.write_bytes(b"Existing")
        next(iter(audio)).with_suffix(".wav.srt").write_bytes(SRT)

    monkeypatch.setattr(transcribe, "_recognize", race)
    with pytest.raises(FileExistsError):
        transcribe.transcribe(root, "takes/one.mp4")
    assert dest.read_bytes() == b"Existing"
    assert not list(root.glob(".jolt-*"))


@pytest.mark.parametrize("bad", [b"", b"Private", b"\xff", SRT.replace(b"01,500", b"00,000")])
def test_invalid_transcripts_are_discarded(media, monkeypatch, bad):
    root, _ = media

    def broken(command, audio, seconds):
        next(iter(audio)).with_suffix(".wav.srt").write_bytes(bad)

    monkeypatch.setattr(transcribe, "_recognize", broken)
    with pytest.raises(ValueError) as err:
        transcribe.transcribe(root, "takes/one.mp4")
    assert "Private" not in str(err.value)
    result = transcribe.transcribe_folder(root, "takes")
    assert not result["written"] and len(result["skipped"]) == 1
    assert "Private" not in json.dumps(result)
    assert not list(root.glob(".jolt-*"))
    assert not (root / "takes/one.srt").exists()


def test_missing_setup_and_invalid_arguments_do_not_launch_whisper(media, monkeypatch):
    root, calls = media
    for bad in ("--help", "../en", "en GB", "en\n"):
        with pytest.raises(ValueError, match="language"):
            transcribe.transcribe(root, "takes/one.mp4", bad)
    monkeypatch.setattr(transcribe.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="whisper-cli"):
        transcribe.transcribe(root, "takes/one.mp4")
    for bad in ("", "model.bin", "https://example.org/model", str(root)):
        monkeypatch.setenv("JOLT_WHISPER_MODEL", bad)
        with pytest.raises(RuntimeError, match="JOLT_WHISPER_MODEL"):
            transcribe.transcribe(root, "takes/one.mp4")
    assert not calls


def test_timeout_leaves_no_partial_file(media, monkeypatch):
    root, _ = media

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 100, output=b"Private")

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="time limit"):
        transcribe.transcribe(root, "takes/one.mp4")
    assert not list(root.glob(".jolt-*"))
    assert not (root / "takes/one.srt").exists()


def test_generated_sidecar_prefers_complete_onscreen_poll(media, monkeypatch):
    from jolt import dialogue, onscreen
    from jolt.captions import _Caption

    root, _ = media
    screen = [
        _Caption(300, 1200, "Who wants dessert?"),
        _Caption(1500, 2100, "Count me in."),
        _Caption(2500, 3200, "Nobody."),
    ]
    monkeypatch.setattr(onscreen, "recover", lambda *_: screen)

    def recognize(command, audio, seconds):
        for wav in audio:
            wav.with_suffix(".wav.srt").write_bytes(
                SRT.replace(b"Private dialogue", b"Who wants dessert?")
            )

    monkeypatch.setattr(transcribe, "_recognize", recognize)
    result = transcribe.transcribe(root, "takes/one.mp4")
    assert result["written"] == 3
    report = dialogue.analyze(root, [result["file"]], phrases=[])
    assert report["groups"][0]["kind"] == "dissent"
    assert "dessert" not in json.dumps([report, result])


def test_context_listens_without_publishing_or_disclosing_words(media, monkeypatch):
    from jolt import context, lines

    root, calls = media
    video = "takes/one.mp4"
    old = root / "takes/old.srt"
    old.with_suffix(".mp4").touch()
    old.write_bytes(SRT)
    temp = []

    def recognize(command, audio, seconds):
        (wav,) = audio
        temp.append(wav.parent)
        assert not wav.is_relative_to(root)
        wav.with_suffix(".wav.srt").write_bytes(SRT)

    monkeypatch.setattr(transcribe, "_recognize", recognize)
    result = context.find_context(root, context.ContextQuery(folder="takes"))
    assert result["listened"] == 1 and result["missing"] == []
    assert result["groups"][0]["kind"] == "repetition"
    assert "Private" not in json.dumps(result)
    assert "excerpts" not in lines.read_dialogue(root, video)
    assert lines.read_dialogue(root, video, excerpts=True)["excerpts"] == ["Private dialogue"]
    assert not lines.read_dialogue(root, video, listen=False)["ranges"]
    assert len(temp) == 3 and all(not p.exists() for p in temp)
    assert not (root / "takes/one.srt").exists()
    assert old.read_bytes() == SRT
    assert not calls


def test_context_preserves_existing_tracks_when_listening_unavailable(media, monkeypatch):
    from jolt import context

    root, calls = media
    video = "takes/one.mp4"
    old = root / "takes/old.srt"
    old.with_suffix(".mp4").touch()
    old.write_bytes(SRT)
    for setting in ["off", "unset", "broken"]:
        if setting == "unset":
            monkeypatch.delenv("JOLT_WHISPER_MODEL")
        if setting == "broken":
            monkeypatch.setenv("JOLT_WHISPER_MODEL", "unavailable")
        result = context.find_context(
            root, context.ContextQuery(folder="takes", listen=setting != "off")
        )
        assert result["listened"] == 0 and result["missing"] == [video]
        assert result["cues"] == 1
        assert bool(result["skipped"]) == (setting == "broken")
    assert not calls


def test_automatic_listening_skips_silent_long_and_linked_subtitles(media):
    root, calls = media
    (root / "takes/one.srt").symlink_to(root / "missing.srt")
    info = {"has_audio": True, "duration": 5}
    inputs = {
        "takes/one.mp4": info,
        "long.mp4": {**info, "duration": 60.1},
        "silent.mp4": {**info, "has_audio": False},
    }
    assert transcribe.listen(root, inputs, []) == {}
    assert not calls


def test_generated_final_cue_is_clipped_to_video(media, monkeypatch):
    from jolt import context

    root, _ = media

    def overshoot(command, audio, seconds):
        for wav in audio:
            wav.with_suffix(".wav.srt").write_bytes(SRT.replace(b"01,500", b"06,000"))

    monkeypatch.setattr(transcribe, "_recognize", overshoot)
    result = context.find_context(root, context.ContextQuery(folder="takes"))
    assert result["cues"] == 1 and not result["skipped"]
    transcribe.transcribe_folder(root, "takes")
    assert (root / "takes/one.srt").read_bytes() == SRT.replace(b"01,500", b"05,000")


def test_second_decode_keeps_separate_lines_and_cleans_word_offsets(media, monkeypatch):
    from jolt import context

    root, _ = media
    calls = []

    def decode(command, audio, seconds):
        (wav,) = audio
        calls.append(command)
        if "-oj" in command:
            words = ["First", "cherry", "pie.", "More", "cherry", "pie.", "Last", "cherry", "pie."]
            wav.with_suffix(".wav.json").write_text(
                json.dumps(
                    {
                        "transcription": [
                            {"text": w, "offsets": {"from": i * 300, "to": (i + 1) * 300}}
                            for i, w in enumerate(words)
                        ]
                    }
                )
            )
        else:
            wav.with_suffix(".wav.srt").write_text(
                "1\n00:00:00,000 --> 00:00:00,900\nFirst.\n\n"
                "2\n00:00:00,900 --> 00:00:01,800\nMore cherry pie.\n\n"
                "3\n00:00:01,800 --> 00:00:02,700\nLast cherry pie.\n"
            )

    monkeypatch.setattr(transcribe, "_recognize", decode)
    result = context.find_context(root, context.ContextQuery(folder="takes"))
    (group,) = result["groups"]
    assert [m["count"] for m in group["moments"]] == [1, 2, 3]
    assert len(calls) == 2 and "-oj" in calls[1] and "-osrt" not in calls[1]
    assert "cherry" not in json.dumps(result)
    assert list((root / "takes").iterdir()) == [root / "takes/one.mp4"]
