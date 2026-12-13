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
Date: 2026-12-13. Prompt summary: write natural, everyday Egyptian Arabic sentences in four
groups (code-switching with English terms; sentences with numbers, percentages, dates, times,
money, phone numbers and units, each with every acceptable Egyptian spoken reading; long and
hard-to-pronounce or emotionally varied sentences; very short utterances). No mention of TTS,
the model, or how the sentences would be scored.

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
uses `masry_eval.lowmem.from_local_lowmem`, which performs the same operations in the same order,
except that it constructs in bf16 on the CPU and moves to the GPU before reading the checkpoint.
Equivalence check: `scripts/verify_low_memory.py equivalence` (bit-identical parameters and
buffers on a reduced-depth model). _Status: pending GPU slot._

Generation is not bit-deterministic on CUDA even with fixed seeds (two upstream loads with the
same seed give different audio). Model equivalence is therefore checked on weights and buffers,
and audio metrics are reported with bootstrap confidence intervals.
