# Prompts for Codex and Claude

[Connect Jolt to your client](install.md), then paste one prompt below. Replace the filenames with files in your media folder. Use a fresh name for each output. For a folder scan, put the recordings directly inside `takes` in your media folder. Times refer to the original recordings in minutes and seconds. For example, `01:12.4` means 72.4 seconds from the start.

## Start with a camera roll

```text
Use Jolt to scout the whole takes folder. You can sample frames
and read short subtitle excerpts. Look for a promise in one clip
and the opposite happening in another. Build a 25-second troll
reel in 9:16, hold on the reaction, then replay the promise at
1.25× zoom. If you can't find that pairing, show me the best
alternative you actually found. Wait for approval before export.
```

For more than 64 recordings, ask for pages of `scout_clips` and narrow the selection before calling `build_reel`. To search spoken words without an existing SRT, [configure transcription](transcription.md).

## Keep the pictures and transcript out of chat

```text
Use Jolt to build a draft from takes with visual=true and troll
style. Use local sound and picture changes only. No preview_frames,
transcription or caption excerpts. Give me timestamps and filenames
for three picks and two alternatives before rendering anything.
```

## Tighten a draft

```text
Keep the first line dry. Cut straight to the reaction. Try deadpan
timing there, then repeat the first line as a callback. Keep the whole
thing under 15 seconds and retime the existing subtitles. Check the mix
and ask before writing the new MP4 and SRT.
```

## Give a cooking fail a punchline

```text
Use Jolt to make a troll cut of pancakes.mp4 under 10 seconds.
Keep my prediction at 00:12–00:14.5 and the flip at 00:41–00:43.
Zoom the second shot to 1.3x. Replace its effects with one bonk
0.2 seconds after the flip ends. Check the mix with repair_mix.
Show me the timing and wait for approval to render flip.mp4.
```

## Open a podcast teaser with the best line

```text
Use Jolt’s clean style for a 25-second maximum cut of interview.mp4.
Open with the quote at 12:08–12:12, then my question at 02:10–02:14
and the guest’s answer at 02:16–02:27. Keep all three lines intact.
Leave room for a breath after each. Show me the cut order and length.
Once I approve, render teaser.mp4 with the original voices only.
```

## Find the highlights in a long stream

```text
Use Jolt’s build_reel on the takes folder. Look for “match point”
in the subtitles and check picture changes too. Suggest up to five
moments for a playful 30-second reel. Show the source times and flag
picks based only on sound or picture. Keep the win at 48:10–48:16
of takes/finals.mp4 as the last shot, replacing another if needed.
Show me the revised plan before I approve rendering highlights.mp4.
```

For word search, put `finals.srt` beside `finals.mp4`. Without subtitle files, drop the phrase request and review the audio and picture picks.

## Build a trailer from three recordings

```text
Use Jolt’s cinema style for a trailer under 15 seconds. In order,
keep the empty stage in setup.mov at 00:05–00:07, the countdown
in backstage.mp4 at 01:20–01:23 and the first crowd roar in
show.mp4 at 00:32–00:36. Keep the countdown clear. Run repair_mix
and flag any unresolved issues. Show me the timeline and effects.
Wait for my approval before rendering opening-night.mp4.
```

## Reuse subtitles after cutting a tutorial

```text
Use Jolt to open with the result in lesson.mp4 at 03:40–03:45,
then show the steps at 00:15–00:32. Use clean style, maximum
26 seconds. Show me the plan. After approval, render quick-tip.mp4.
Use that same edit with retime_captions, mapping lesson.mp4 to
lesson.srt. Save quick-tip.srt and report the caption counts.
```

Start with an existing UTF-8 SRT timed to the original video. Open the new MP4 and SRT together in your player.
