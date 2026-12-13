# Phase C: blind listening test

## Why

ASR cannot judge code-switching, and only loosely judges how numbers are read
(docs/results.md items 4–5). MOS predictors trained on English are only indicative for
Arabic. Human judgements fill these gaps.

## Design

All parameters are in `configs/listening.yaml`, and the selection is in
`listening_test/plan.json`.

- **Item selection:** a fixed seed (20261213) draws the items. Only items where all three
  systems produced audio of at most 14 s are eligible, and no item is reused across sections.
- **Loudness:** every clip is RMS-matched to −23 dBFS, with peaks limited to −1 dBFS, at its
  native sample rate. This removes loudness as a cue.
- **Sections:** there are 98 trials and about 10 minutes of audio, so about 30 minutes with
  answering.
  - **a. CMOS pairs (32):**
    - 15 Masry vs base VoxCPM2 and 15 Masry vs Habibi-TTS, each split across Habibi EGY 4,
      FLEURS 4, blind code-switch 4 and blind robustness 3 (no long paragraphs);
    - 2 attention checks, with the identical clip on both sides (expected answer 0).
    - Scale: −3 (A much better) to +3 (B much better), answering "which sounds more natural
      Egyptian and clearer". The text is shown.
  - **b. Code-switch (36 = 12 items × 3 systems):**
    - "Were the English words pronounced correctly?" (all / most / few / none);
    - "How natural is the mix?" (1–5).
  - **c. Numbers (30 = 10 items × 3 systems):**
    - "Was every number, date and time read correctly?" (yes / partly / no), plus an optional
      free-text note.
  - **d. Own voice (optional):**
    - the rater's own recorded voice is cloned by all three systems;
    - "How much does this sound like you?" (1–5).
- **Blinding:**
  - the page never contains system or file names;
  - each rater session gets random opaque tokens per clip, mapped to files only on the
    server (`results/listening/sessions/`);
  - item order within each section and the A/B side are randomised per rater, and the seed is
    recorded in every answer;
  - a clip must be played to the end before the answer can be submitted.
- **Saving:** each answer is appended at once to `results/listening/<rater>_<start>.jsonl`.
  Reopening the page with the same name resumes the session.

## Run

```bash
python3 listening_test/server.py          # http://localhost:8765 (binds 127.0.0.1)
uv run python scripts/analyze_listening.py
uv run python scripts/export_listening.py # zip for more raters (needs only Python 3)
```

## Analysis

- **CMOS** is side-corrected, so positive means Masry was preferred. It is reported as a mean
  with a bootstrap CI that resamples raters and then trials.
  - Raters who fail an attention check (|score| > 1 on the identical pair) are excluded.
- **Single-clip sections** report per-system answer shares and mean ratings.
- **One rater is anecdotal.** The summary says so explicitly, and conclusions need at least
  3 native Egyptian raters.

## Known limitations

- The author of the evaluation (the model owner's team) is not a neutral rater. The first
  rater is the project owner.
- Native sample rates differ: VoxCPM is 48 kHz and Habibi-TTS is 24 kHz. A trained ear could
  tell the systems apart by bandwidth.
- The audio files in the exported bundle are named by system. Raters are asked not to open
  the folder.
