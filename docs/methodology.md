# Evaluation methodology

## Test data

| Block | Source | Selection | Notes |
|---|---|---|---|
| Egyptian dialect (100) | `SWivid/Habibi` EGY test (MGB-3-derived), commit `1d247ff` | seeded sample (seed 20261213), 2–15 s | has ground-truth audio |
| Read speech (40) | `google/fleurs` ar_eg test, commit `70bb2e8` | one row per unique sentence, seeded | mostly MSA, read by Egyptian speakers |
| Cloning references (10) | Habibi EGY test | 3–10 s, distinct speakers, disjoint from target speakers | gender not in metadata; labeled separately |
| Handwritten blocks (code-switch, normalization, robustness) | **blind set** written by a separate agent with no context | all items | see below |

Exact selection is reproduced by `scripts/build_testset.py --config configs/testset.yaml`.

### Who wrote the handwritten sentences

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
- the continuous score is the **best-variant CER**: the minimum CER over the variants, using
  the Egyptian wav2vec2 ASR;
- an output **passes** if its best-variant CER is ≤ 0.10, about twice the ASR's own CER on real
  Egyptian speech. *Post-hoc:* the pre-registered criterion was an exact match against a
  variant. It was 0 for every system, because any ASR slip anywhere in the sentence fails it,
  so the threshold was added after seeing the results. Exact match is still reported.
  - The pass criterion covers the whole sentence. A number that is only partly misread can
    therefore still pass. Scoring the number span alone is future work.
- Whisper writes digits, so it cannot score spoken forms; it is not used for this block.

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
- **Normalization items:** best-variant CER and pass rate (see above).
- **Capping:** per-item CER and WER are capped at 1.0 in the means, because a looping Whisper
  transcript reached CER 41.7 on a single item. Uncapped values are kept in `per_item.csv`.
- **Speaker similarity:** cosine similarity between speaker embeddings of the output and of
  the original, unmodified reference prompt.
  - The model is the Seed-TTS-eval WavLM-large ECAPA-TDNN.
  - The checkpoint's sha256 is verified at load. The fallback model is used only when it is
    explicitly allowed; it was not used in this run.
- **Naturalness:** UTMOS22-strong (the model used in the Habibi-TTS paper), UTMOSv2 and
  DNSMOS OVRL. These are English-trained predictors, so they are only indicative for Arabic.
- **Robustness:**
  - Unintelligible output ("hallucination" in the code): primary-ASR CER above 0.5.
    - The headline uses only the blocks whose references are plain Arabic text read as
      written: Habibi, FLEURS and robustness, the `common_clean` group.
    - On the code-switch and normalization blocks, the reference contains English words or
      spoken-form variants. There, CER > 0.5 says more about the ASR than about the audio.
  - Duration outlier: seconds per normalized character more than 2× or less than 0.5× the
    median over all synthetic outputs.
- **Statistics:**
  - Mean with a 95% percentile bootstrap CI (2,000 resamples over items, seed 0).
  - Paired comparison of Masry against each other system on the same items: mean difference
    with a bootstrap CI, plus a two-sided Wilcoxon signed-rank test.
  - Holm correction within each group, over the primary metrics × both comparisons.
    - The uncapped CERs, RTF and duration outliers are descriptive and not in the family.
    - There is no correction across groups. The headline claims come from `common_clean` and
      `common`; per-block results are exploratory.
  - Bootstrap resampling is over items. It ignores clustering by the 10 reference speakers,
    so the CIs are somewhat narrow for SIM.
  - Binary metrics use Wilcoxon on the paired 0/1 differences. That is close to, but not the
    same as, McNemar's test.
- **Groups:**
  - `common`: the 256 items every system produced.
  - `common_clean`: the 170 of those from Habibi, FLEURS and robustness.
  - Post-hoc: `common`, `common_clean`, the CER cap and the normalization pass threshold were
    added after the first look at the results (commit 6284e11 and later), as docs/review.md
    records.

## Listening-test wording change (2026-12-13 17:08Z)

The first rater found "أطبع كمصري" unclear. All on-screen questions and introductions were
reworded into plainer everyday Egyptian. The CMOS question became "أنهي صوت طبيعي أكتر، كأنه
واحد مصري بيتكلم بجد، وكلامه واضح؟".

Response options, scales, item selection, order and the A/B sides did not change, and
existing sessions were kept. **0 answers** had been given under the old wording: the first
session existed, but none of its answers were saved yet.

## Pilot listening run discarded (2026-12-13)

A pilot run of the listening test had 1 rater and 17 answers, from 17:05Z to 17:22Z. At the
rater's request it was stopped and all its answers were deleted, including the backup copy,
the session files and the Windows-side copy. Nothing from it was analysed or committed.

The reason was that many test texts were unsuitable for judging naturalness.
`scripts/flag_text_quality.py` (output in `results/text_quality_flags.csv`) flags:

| Source | Flagged | Main reasons |
|---|---|---|
| Habibi EGY | 45/100 | verbatim transcripts of spontaneous broadcast speech: cut-off words ("بـ بالروح"), fillers ("آآ"), repeated words ("و و و"), fragments that start or end mid-clause, inconsistent spelling |
| FLEURS | all 40 by register, 2/40 by the heuristic | read Modern Standard Arabic, not Egyptian |
| Blind sets | 1/122 | — |

The automated results in docs/results.md still stand as measured on those texts. The
clean-vs-flagged sensitivity analysis and the redesigned listening tests were done later; see
[results.md](results.md).

## Test set v2: clean everyday Egyptian (2026-12-13)

After the pilot listening run was discarded, the owner chose a v2 set. It has two parts:
- the hand-written blind items (code-switch, numbers, robustness, clone-stress);
- 50 new everyday Egyptian sentences (`data/testset/egy_daily_v1.yaml`), written by a
  separate agent that had no context about the systems.

**Proofreading:** all 172 texts were proofread by a **context-free LLM acting as a Cairene
proofreader**. It saw only the texts, not the systems or the evaluation. The owner decided not
to review the texts personally. The result is in `data/testset/review_v2_auto.json`:
- 170 ok, 2 fixed, 0 dropped;
- `norm_23`: "مساءً" → "بالليل" (MSA word in colloquial text);
- `rob_03`: "كانت مشوار" → "كان مشوار" (gender agreement).

This review is **not** a native human review, which is a limitation.

**Generation and scoring:**
- `scripts/build_testset_v2.py` writes `data/testset/v2/` with the 50 daily items and the
  2 fixed items.
- The fixed items keep their v1 reference speaker and seed. The daily items continue the v1
  reference rotation and use the same seed scheme and generation settings.
- Audio goes to `results/gen_v2/` and scores to `results/scores_v2/`, using the same pinned
  scorers. The v1 results are unchanged.
