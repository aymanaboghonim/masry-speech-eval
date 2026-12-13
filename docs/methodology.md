# Evaluation methodology

## Test data

| Block | Source | Selection | Notes |
|---|---|---|---|
| Egyptian dialect (100) | `SWivid/Habibi` EGY test (MGB-3-derived), commit `1d247ff` | seeded sample (seed 20261213), 2–15 s | has ground-truth audio |
| Read speech (40) | `google/fleurs` ar_eg test, commit `70bb2e8` | one row per unique sentence, seeded | mostly MSA, read by Egyptian speakers |
| Cloning references (10) | Habibi EGY test | 3–10 s, distinct speakers, disjoint from target speakers | gender not in metadata; labeled separately |
| Handwritten blocks (code-switch, normalization, robustness) | **blind set** written by an independent agent | all items | see below |

Exact selection is reproduced by `scripts/build_testset.py --config configs/testset.yaml`.

### Independence of the handwritten sentences

The handwritten sentences were **not** written by the agent running the evaluation. They were
written by a separate agent whose prompt asked only for natural Egyptian Arabic sentences in
four groups. It had no information about the model under test, the evaluation, or the
metrics. The evaluation agent may not edit their wording.
Date: 2026-12-13. The exact prompt is recorded verbatim in
[blind_set_prompt.md](blind_set_prompt.md). The agent was a fresh general-purpose agent with no
conversation context. The examples in the prompt (e.g. ٣.٥٪) were chosen by the evaluator to
define coverage, not wording. The agent produced the YAML in one pass, with no edits.

The robustness *conditions* (2–4 s references, references with noise at 10 dB SNR,
cross-gender references) are defined by the harness in `configs/testset.yaml`
(`clone_conditions`) and applied on top of blind-set texts.

An earlier draft written by the evaluation agent was discarded as test data and is kept only
for transparency in `docs/archive/handwritten_draft_by_harness_agent.yaml`.

## Normalization ground truth (BY DESIGN)

There is no authoritative reference for how Egyptian speakers read decimals, dates, times,
currency or phone numbers. Several readings are equally valid (e.g. `٣.٥٪` as "تلاتة ونص في
المية" or "تلاتة فاصلة خمسة في المية"). Therefore, **by design**:

- each normalization item has a **list of acceptable spoken variants**, taken from the blind set;
- an output **passes** if the ASR transcript, after Arabic text normalization, exactly matches
  **any** variant;
- we also report the **best-variant CER** (minimum CER over the variants) as a continuous score.

The only external reference is the model card's own example (`٨٥٪ → "خمسة وتمانين فالمية"`),
which is the claim under test. It is not treated as a general rule.

## Model loading

The upstream voxcpm 2.0.3 loader needs ~13–14 GB host RAM (docs/setup_audit.md #1). The harness
uses `masry_eval.lowmem.from_local_lowmem`. It does the same operations in the same order with
three changes:
1. the model is built directly on the GPU in bf16;
2. the RoPE buffers, which are not in the checkpoint, are recomputed on the CPU exactly as
   upstream computes them;
3. the checkpoint is streamed into the parameters one tensor at a time.

**Equivalence check:** `scripts/verify_low_memory.py equivalence --variant lowmem` loads a
reduced-depth model with random weights both ways. **Result (2026-12-13): PASS.** All 403
parameters and buffers are bit-identical (dtype, shape and values).

**Full-size load:** 7.2 s, peak process RSS 6.0 GB. Under WSL2 the RSS includes the GPU
allocations (5.0 GB CUDA), so the CPU-side overhead is about 1 GB.

Note: an earlier variant that built the model on the CPU and then called `.to("cuda")` failed
under WSL2 with a CUDA OOM at about 4 GB allocated. That variant is not used.

Generation is not bit-deterministic on CUDA even with fixed seeds: two upstream loads with the
same seed give different audio. Model equivalence is therefore checked on weights and buffers,
and audio metrics are reported with bootstrap confidence intervals.

## Generation protocol

- **Systems:**
  - `masry`: VoxCPM2 with the Masry-Speech LoRA.
  - `voxcpm2_base`: the same loaded instance with the LoRA disabled, so it uses identical base
    weights.
  - `habibi_tts`: Habibi-TTS Specialized EGY, the external Egyptian baseline.
- **Settings for masry and base:** identical, taken from the model card. `cfg_value=1.5`, 10
  steps, `normalize=False`, text prefix `"، "`, `retry_badcase=True`. Using the same settings
  for both isolates the effect of the LoRA. The base model might do better with its own default
  `cfg_value=2.0`; this is a stated limitation.
- **Cloning:** every item is synthesized from a reference prompt passed as `reference_wav_path`,
  with no transcript.
  - Item *k* uses reference `refs[k mod 10]`, assigned in manifest order.
  - Habibi-TTS (F5-TTS) requires a transcript of its reference. It gets the Habibi transcript of
    the same reference.
- **Seeds:** each item's seed is derived as `sha256("<seed>:<item id>")`. Seeds therefore do not
  depend on run order, and a resumed run reproduces them.
- **Clone stress conditions** (12 items, on blind-set texts):
  - the reference cropped to 2, 3 or 4 s;
  - white noise added at 10 dB SNR (seeded);
  - a reference of the opposite gender.
  - Gender comes from median F0 (pYIN; below 165 Hz → male). It is a heuristic, and two
    references are flagged as ambiguous.
  - Habibi-TTS is not run on the cropped-reference items, because no transcript exists for a
    cropped reference.
- **Outputs:** each item writes a wav and a JSON record atomically, and the record is written
  last. A rerun of `scripts/run_all.sh` skips finished items.

## Metrics

- **Intelligibility:** CER (primary) and WER between the input text and an ASR transcript,
  both normalized with `masry_eval.textnorm.normalize`. Normalization follows the Open
  Universal Arabic ASR Leaderboard, plus ى→ي, ة→ه and tatweel removal.
  - Primary ASR: `IbrahimAmin/egyptian-arabic-wav2vec2-xlsr-53`. This is the "WER-S" model of
    the Habibi-TTS paper.
  - Second opinion: `openai/whisper-large-v3-turbo`. It can emit Latin script, so it is also
    used for the code-switch English-token recall: the share of the reference's Latin-script
    tokens that appear verbatim in the transcript.
  - Ground-truth recordings are transcribed too, which gives the error floor of each ASR on
    real Egyptian speech.
- **Normalization items:** exact match against any acceptable variant, and best-variant CER
  (see above).
- **Speaker similarity:** cosine similarity between speaker embeddings of the output and of
  the original, unmodified reference prompt. The model is the Seed-TTS-eval WavLM-large
  ECAPA-TDNN if its checkpoint is available; otherwise `microsoft/wavlm-base-plus-sv`. The
  results report which one was used.
- **Naturalness:** UTMOS22-strong (the model used in the Habibi-TTS paper), UTMOSv2 and
  DNSMOS OVRL. These are English-trained predictors, so they are only indicative for Arabic.
- **Robustness:**
  - Hallucination: primary-ASR CER above 0.5.
  - Duration outlier: seconds per normalized character more than 2× or less than 0.5× the
    median over all synthetic outputs.
- **Statistics:**
  - Mean with a 95% percentile bootstrap CI (2,000 resamples over items, seed 0).
  - Paired comparison of Masry against each other system on the same items: mean difference
    with a bootstrap CI, plus a two-sided Wilcoxon signed-rank test.
