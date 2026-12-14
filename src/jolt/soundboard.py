"""Build a standalone, offline audition page from the synthesized cue library."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io.wavfile import read

from . import engine, foley, reactions, score
from .model import DURATIONS

_PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src data:">
<title>Jolt · Soundboard</title>
<style>
:root {color-scheme:dark;--ink:#16141e;--paper:#fff8e7;--gold:#ffdb55;--hot:#ff5839;
       --muted:#b7afc3;--rule:#423b4e;--mono:ui-monospace,Consolas,monospace}
* {box-sizing:border-box}
body {margin:0;background:var(--ink);color:var(--paper);font:16px system-ui,sans-serif}
main {max-width:1280px;margin:auto;padding:clamp(20px,4vw,56px) clamp(16px,4vw,54px) 90px}
button,input {font:inherit;color:inherit;background:none;border:0;min-height:44px}
button {padding:0;cursor:pointer;touch-action:manipulation}
:focus-visible {outline:3px solid var(--gold);outline-offset:3px}
[hidden] {display:none!important}
header,nav,.filters,.name,.pad,.label {display:flex;align-items:center}
header {gap:24px;justify-content:space-between;padding-bottom:26px}
h1 {margin:0;font:900 clamp(30px,5vw,68px)/1 Arial,sans-serif;letter-spacing:-.066em}
h1 b {display:inline-block;margin:0 .07em 0 0;transform:skew(-10deg);
      font-weight:1000;font-size:1.16em;text-shadow:.04em .06em 0 var(--hot)}
.bolt {height:1em;width:.72em;vertical-align:-.1em;margin-right:.12em;fill:var(--gold)}
#count,.duration,.index {font:600 13px var(--mono);font-variant-numeric:tabular-nums}
#count {color:var(--gold);white-space:nowrap}
nav {position:sticky;top:0;z-index:1;gap:18px;background:var(--ink);
     padding:16px 0;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.filters {gap:5px}
.filters button,#stop {padding:0 15px;font-size:14px;font-weight:650;border-radius:9px}
.filters button:hover {background:var(--rule)}
.filters button[aria-pressed=true] {background:var(--gold);color:var(--ink)}
.search {flex:1;display:flex;align-items:center;gap:8px;min-width:120px;
         background:#262231;padding:0 14px;color:var(--muted);border-radius:9px}
.search:focus-within {outline:2px solid var(--gold)}
.search input {width:100%;min-width:0;color:var(--paper);outline:none}
input::placeholder {color:var(--muted)}
#stop {display:flex;align-items:center;gap:9px;border:1px solid var(--rule)}
#stop:before {content:"";width:11px;height:11px;background:var(--hot);border-radius:2px}
#stop:disabled {opacity:.5;cursor:default}
#pads {display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,250px),1fr));gap:12px;margin-top:20px}
.pad {background:#24212f;border:1px solid var(--rule);border-radius:14px;position:relative}
.pad:hover {background:#2d2839;border-color:#756a83}
.pad.active {background:var(--paper);color:var(--ink);border-color:var(--paper)}
.play {width:100%;padding:12px 15px 14px;border-radius:14px;text-align:left;min-width:0}
.name {height:30px;gap:10px;padding-right:36px}
.label {font-weight:730;font-size:17px;letter-spacing:-.03em;overflow-wrap:anywhere}
.index {color:var(--muted);font-size:11px}
.icon {display:grid;place-items:center;width:29px;height:29px;flex-shrink:0;border-radius:50%;background:var(--gold)}
.icon:before {content:"";border:6px solid transparent;border-left:9px solid var(--ink);margin-left:8px}
.active .icon {background:var(--hot)}
.active .icon:before {margin:0;border:0;background:var(--ink);width:10px;height:10px;border-radius:1px}
.copy {position:absolute;top:5px;right:4px;display:grid;place-items:center;
       width:44px;height:44px;color:var(--muted);border-radius:10px}
.copy:hover {background:#9889ac2d;color:var(--paper)}
.active :is(.copy,.duration,.index) {color:#574c5d}
.line {display:flex;gap:12px;align-items:center;margin-top:13px;color:var(--muted)}
.wave {position:relative;display:block;flex:1;height:33px;color:var(--hot)}
.wave svg {display:block;width:100%;height:100%;fill:currentColor}
.active .wave {color:#cbbfb6}
.progress {position:absolute;inset:0;color:var(--hot);clip-path:inset(0 100% 0 0)}
.duration {font-size:12px}
#empty {text-align:center;padding:5vh 0;color:var(--muted)}
#message {position:fixed;bottom:18px;left:50%;transform:translateX(-50%);padding:12px 20px;
          border-radius:14px;background:var(--gold);color:var(--ink);font-weight:700;
          box-shadow:0 4px 18px #0005;text-align:center;z-index:2}
#message:empty {display:none}
@media(max-width:760px) {
  header {padding-bottom:18px;gap:7px}
  nav {flex-wrap:wrap;gap:8px;padding:10px 0}
  .filters {order:3;width:100%;justify-content:space-between}
  .filters button {padding:0 12px}
  #count {font-size:11px}
}
@media(max-width:420px) {h1 {font-size:26px} #count {white-space:normal;text-align:right}}
</style>
<main>
  <header>
    <h1><svg class="bolt" viewBox="0 0 72 100" aria-hidden="true"><path d="M37 0H72L43 39L71 33L8 100L26 55L0 62Z"/></svg><b>Jolt</b> Soundboard</h1>
    <span id="count" aria-live="polite"></span>
  </header>
  <nav aria-label="Sound controls">
    <div class="filters" aria-label="Show cues" role="group"></div>
    <label class="search">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
        <circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>
      </svg>
      <input type="search" placeholder="Find a cue" aria-label="Find a cue" autocomplete="off">
    </label>
    <button id="stop" disabled title="Stop playback (Esc)">Stop</button>
  </nav>
  <section id="pads" aria-label="Sound previews"></section>
  <p id="empty" hidden>No matching cues. Try a different name or filter.</p>
  <div id="message" role="status"></div>
  <noscript>Enable JavaScript to play these previews.</noscript>
</main>
<template id="tile">
  <article class="pad">
    <button class="play" aria-pressed="false">
      <span class="name"><span class="icon"></span><span class="label"></span><span class="index"></span></span>
      <span class="line"><span class="wave" aria-hidden="true"></span><span class="duration"></span></span>
    </button>
    <button class="copy">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
        <rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V3H3v13h2"/>
      </svg>
    </button>
  </article>
</template>
<script>
"use strict";
const cues = __CUES__;
const $ = (s, parent=document) => parent.querySelector(s);
const search = $("input"), stopButton = $("#stop");
let active = null, frame, timer, group = "All";
function message(text) {
  clearTimeout(timer);
  $("#message").textContent = text;
  timer = setTimeout(() => $("#message").textContent = "", 1700);
}
async function copy(name) {
  try {
    await navigator.clipboard.writeText(name);
  } catch {
    // Some browsers restrict the Clipboard API on local files.
    const box = document.createElement("textarea");
    box.value = name;
    box.style.cssText = "position:fixed;left:-999px;top:0";
    const previous = document.activeElement;
    document.body.append(box);
    box.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch {}
    box.remove();
    previous.focus({preventScroll:true});
    if (!ok) return window.prompt("Copy cue name", name);
  }
  message("Copied “" + name + "”");
}
function stopSound() {
  if (!active) return;
  cancelAnimationFrame(frame);
  active.audio.pause();
  active.pad.classList.remove("active");
  active.progress.style.clipPath = "";
  active.button.setAttribute("aria-pressed", "false");
  active = null;
  stopButton.disabled = true;
}
function toggle(cue, pad, button, progress) {
  const same = active?.pad === pad;
  stopSound();
  if (same) return;
  const audio = new Audio(cue.audio);
  active = {audio, pad, button, progress};
  audio.volume = 0.72;
  stopButton.disabled = false;
  button.setAttribute("aria-pressed","true");
  pad.classList.add("active");
  audio.onended = () => { if (active?.audio === audio) stopSound(); };
  function draw() {
    if (active?.audio !== audio) return;
    const fraction = Math.min(1, audio.currentTime / (audio.duration || cue.duration));
    progress.style.clipPath = "inset(0 " + (100 - 100*fraction) + "% 0 0)";
    frame = requestAnimationFrame(draw);
  }
  audio.play().then(draw).catch(() => {
    if (active?.audio === audio) {
      stopSound();
      message("Could not play " + cue.name);
    }
  });
}
const pads = cues.map((cue, i) => {
  const pad = $("#tile").content.firstElementChild.cloneNode(true);
  const button = $(".play", pad), copyButton = $(".copy", pad);
  $(".label", pad).textContent = cue.name;
  $(".duration", pad).textContent = cue.duration + " s";
  $(".index", pad).textContent = String(i+1).padStart(2,"0");
  const bars = cue.wave.map((h, x) =>
    '<rect x="'+(4*x)+'" y="'+(32-h)+'" width="2.65" height="'+(2*h)+'" rx="1.25"/>').join("");
  const shape = '<svg viewBox="0 0 256 64" preserveAspectRatio="none">'+bars+'</svg>';
  $(".wave", pad).innerHTML = shape+'<span class="progress">'+shape+'</span>';
  button.setAttribute("aria-label", "Play " + cue.name);
  button.onclick = () => toggle(cue, pad, button, $(".progress", pad));
  button.title = cue.hint || ("Play " + cue.name);
  copyButton.title = "Copy cue name";
  copyButton.setAttribute("aria-label", "Copy " + cue.name);
  copyButton.onclick = () => copy(cue.name);
  $("#pads").append(pad);
  return pad;
});
function filter() {
  const term = search.value.trim().toLowerCase();
  let visible = 0;
  cues.forEach((cue, i) => {
    const show = (group === "All" || group === cue.group) && cue.name.toLowerCase().includes(term);
    pads[i].hidden = !show;
    if (show) visible++;
  });
  if (active?.pad.hidden) stopSound();
  $("#count").textContent = visible + " / " + cues.length + " cues";
  $("#empty").hidden = visible !== 0;
  for (const button of $(".filters").children)
    button.setAttribute("aria-pressed", String(button.textContent === group));
}
for (const name of new Set(["All", ...cues.map(c => c.group)])) {
  const button = document.createElement("button");
  button.textContent = name;
  button.onclick = () => { group = name; filter(); };
  $(".filters").append(button);
}
search.oninput = filter;
stopButton.onclick = stopSound;
document.addEventListener("keydown", event => { if (event.key === "Escape") stopSound(); });
filter();
</script>
</html>
"""


def _waveform(path: Path) -> list[int]:
    """Measure the actual stereo waveform in 64 equally spaced windows."""
    _, pcm = read(path)
    audio = pcm.astype(np.float32)
    windows = np.array_split(audio, 64)
    rms = np.array([np.sqrt(np.mean(x * x)) for x in windows])
    return np.maximum(2, np.rint(31 * np.sqrt(rms / max(1, rms.max())))).astype(int).tolist()


def _preview(path: Path, bitrate: int) -> str:
    """Use a seekable output so FFmpeg can write the MP3 gapless metadata."""
    target = path.with_suffix(".mp3")
    engine._run(
        "ffmpeg",
        [
            *engine._input(path),
            "-map_metadata",
            "-1",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            f"{bitrate}k",
            str(target),
        ],
        timeout=30,
    )
    return "data:audio/mpeg;base64," + base64.b64encode(target.read_bytes()).decode("ascii")


def build(output: Path) -> None:
    """Create an offline HTML file exclusively. Existing files are left intact."""
    if output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("Use a new HTML filename")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Soundboard output already exists")
    # Reserve headroom for the page, MP3 headers, frame padding and base64 encoding.
    seconds = sum(DURATIONS.values())
    bitrate = next((b for b in (96, 80, 64, 56, 48, 40) if b * seconds <= 13_500), 32)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        foley.generate(folder)
        score.generate(folder)
        reactions.generate(folder, set(DURATIONS))
        cues = []
        for name, duration in DURATIONS.items():
            path = folder / f"{name}.wav"
            group = "Music" if name in engine._MUSIC else "Effects"
            cues.append(
                {
                    "name": name,
                    "duration": duration,
                    "group": "Reactions" if name in reactions.DURATIONS else group,
                    "hint": reactions.HINTS.get(name, ""),
                    "wave": _waveform(path),
                    "audio": _preview(path, bitrate),
                }
            )
    data = json.dumps(cues, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as out:
        out.write(_PAGE.replace("__CUES__", data))
