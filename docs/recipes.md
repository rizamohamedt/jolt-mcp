# Five edits to try in Claude

[Connect Claude to Jolt](../README.md#connect-claude), then paste one prompt below. Replace the filenames with files in your media folder. Use a fresh name for each output. Times refer to the original recordings in minutes and seconds. For example, `01:12.4` means 72.4 seconds from the start.

## 1. Give a cooking fail a punchline

```text
Use Jolt to make a troll cut of pancakes.mp4 under 10 seconds.
Keep my prediction at 00:12–00:14.5 and the flip at 00:41–00:43.
Zoom the second shot to 1.3x. Replace its effects with one bonk
0.2 seconds after the flip ends. Check the mix with repair_mix.
Show me the timing and wait for approval to render flip.mp4.
```

## 2. Open a podcast teaser with the best line

```text
Use Jolt’s clean style for a 25-second maximum cut of interview.mp4.
Open with the quote at 12:08–12:12, then my question at 02:10–02:14
and the guest’s answer at 02:16–02:27. Keep all three lines intact.
Leave room for a breath after each. Show me the cut order and length.
Once I approve, render teaser.mp4 with the original voices only.
```

## 3. Find the highlights in a long stream

```text
Use Jolt’s find_moments on finals.mp4. Give me six loud moments
to check, each with a five-second lead-in. I already want the win
at 48:10–48:16. Ask which other moments I want and get my exact times.
Then plan a playful cut under 30 seconds ending with the win.
Show me the plan before I approve rendering highlights.mp4.
```

A loud moment could be music or a mic bump. Listen to each suggestion before picking it.

## 4. Build a trailer from three recordings

```text
Use Jolt’s cinema style for a trailer under 15 seconds. In order,
keep the empty stage in setup.mov at 00:05–00:07, the countdown
in backstage.mp4 at 01:20–01:23 and the first crowd roar in
show.mp4 at 00:32–00:36. Keep the countdown clear. Run repair_mix
and flag any unresolved issues. Show me the timeline and effects.
Wait for my approval before rendering opening-night.mp4.
```

## 5. Reuse subtitles after cutting a tutorial

```text
Use Jolt to open with the result in lesson.mp4 at 03:40–03:45,
then show the steps at 00:15–00:32. Use clean style, maximum
26 seconds. Show me the plan. After approval, render quick-tip.mp4.
Use that same edit with retime_captions, mapping lesson.mp4 to
lesson.srt. Save quick-tip.srt and report the caption counts.
```

Start with an existing UTF-8 SRT timed to the original video. Open the new MP4 and SRT together in your player.
