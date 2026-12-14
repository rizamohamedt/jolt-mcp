# How much does mix repair turn down the effects?

With automatic ducking already on, **5,905 of 11,330 active windows** exceeded Jolt’s −12 dB limit. After repair, **zero** exceeded it. The tradeoff was substantial. Across the 86 spans that needed correction, the median reduction was 14.9 dB. A dip that deep leaves about 18% of the effect’s previous amplitude. Swoosh over the quieter foreground needed the largest reduction at 28.6 dB.

## Results

Each pass covers all 44 built-in sounds at two foreground levels. A span counts as affected if at least one of its active windows exceeds the limit. The worst ratio is the largest cue-to-foreground RMS ratio across those windows.

| Foreground RMS (dBFS) | Pass | Over limit / active | Affected spans | Worst ratio |
| ---: | --- | ---: | ---: | ---: |
| −30 | Before | 4,460 / 5,174 (86.20%) | 44/44 | +16.08 dB |
| −30 | After | 0 / 5,174 (0.00%) | 0/44 | −12.50 dB |
| −18 | Before | 1,445 / 6,156 (23.47%) | 42/44 | +2.50 dB |
| −18 | After | 0 / 6,156 (0.00%) | 0/44 | −12.50 dB |
| Both | Before | 5,905 / 11,330 (52.12%) | 86/88 | +16.08 dB |
| Both | After | 0 / 11,330 (0.00%) | 0/88 | −12.50 dB |

## Reproduce

From the repository root, with FFmpeg, ffprobe and libx264 available, run the [benchmark](mix.py).

```sh
uv sync --frozen
uv run --offline --no-sync python benchmarks/mix.py
```

Use `--json` for each sound’s counts, peak ratios and applied attenuation. Use `--smoke` to check bonk, bruh and rimshot at both levels. The full run above used Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1 and FFmpeg 9.0.2.

## Measurement

1. Generate a 48 kHz stereo foreground with a 135 Hz fundamental, harmonics, vibrato and four amplitude pulses per second. Repeat the same waveform at −30 and −18 dBFS RMS. Give every cue a gain of −16 dB and turn on automatic ducking. Play the whole cue against the foreground, always starting at the same waveform phase. Leave at least half a second between cues.
2. The [audit](../src/jolt/audit.py) divides each span into 20 ms windows and includes its final partial window. It measures stereo RMS energy before limiting and AAC encoding. The foreground gate excludes 982 of the 12,312 windows because their RMS is at or below 0.008. For each remaining window, the ratio is `20 log10(cue RMS / foreground RMS)`, with a −120 dB floor. Count values strictly above −12 dB.
3. The [repair pass](../src/jolt/repair.py) attenuates the effects over each affected span by the peak excess plus 0.5 dB, rounded up to a tenth of a decibel and capped at 96 dB. It runs the audit again. The benchmark checks that the active window count stays fixed in every span and that the measured peak change agrees with each dip to within 0.001 dB.

The two 32-second music cues, loop and rhythm, account for 5,888 of the 11,330 active windows. The affected-span count gives each sound equal weight at each level.

The meter used to select the correction also evaluates it, so this tests whether the gain envelope meets a numerical target. It cannot establish speech intelligibility or listener preference. Real speech, overlapping effects and encoded playback need separate checks.
