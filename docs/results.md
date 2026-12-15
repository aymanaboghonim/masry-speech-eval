# Results: Masry-Speech vs base VoxCPM2 vs Habibi-TTS (Egyptian Arabic)

- **Run date:** 2026-12-13.
- **Hardware:** one RTX 3070 Laptop GPU (8 GB) under WSL2.
- **How it was produced:** every number here comes from `results/summary.csv` and
  `results/paired.csv`, written by `bash scripts/run_all.sh score aggregate`.
- **Setup:** see `docs/methodology.md` for the test set, prompts and metric definitions, and
  `docs/limitations.md` for the caveats. Read both before quoting anything here, especially the
  open contamination question.
- **Revision:** this file was revised after a review by a fresh-context reviewer agent (`docs/review.md`). Choices
  marked *post-hoc* were made after the first look at the results.

## Systems

| System | What it is | Settings |
|---|---|---|
| `masry` | `openbmb/VoxCPM2` @ `7936080b` + LoRA `MLOpsMENA/Masry-Speech` @ `dadd9311` | Model-card settings: cfg 1.5, 10 steps, `"، "` prefix, `retry_badcase` |
| `voxcpm2_base` | The same model and process with the LoRA disabled | Same settings |
| `habibi_tts` | Habibi-TTS Specialized EGY (F5-TTS) @ `3ad11a15`, habibi-tts 0.1.3 | Package defaults: nfe 32, cfg 2.0, sway −1 |
| `ground_truth` | The real recordings, Habibi EGY and FLEURS ar_eg test only | — |

All three systems clone the same reference prompt for each item, with the same per-item
seed.
- Habibi-TTS also gets the reference transcript, which F5-TTS requires.
- Habibi-TTS was skipped for the 6 items with a 2–4 s cropped reference, because no
  transcript exists for the cropped audio.

## Headline: plain-Arabic items (`common_clean`, n = 170 per system)

These are the items every system produced whose reference is plain Arabic read as written:
Habibi EGY 100, FLEURS ar_eg 40 and blind robustness 30.
- Code-switch and normalization items are reported separately below, because ASR-based scores
  are not reliable there.
- Each cell is the mean with a 95% bootstrap CI.
- ↓ means lower is better.
- Per-item CER and WER are capped at 1.0 (*post-hoc*; this only changes Whisper means, see the
  notes).
- The ground-truth column covers the 140 Habibi + FLEURS items only. It shows the ASR and MOS
  floor, not a competitor.

| Metric | Ground truth (n=140) | Habibi-TTS | **Masry** | Base VoxCPM2 |
|---|---|---|---|---|
| CER, Egyptian wav2vec2 ↓ | 0.054 [0.047, 0.061] | **0.052** [0.040, 0.067] | 0.087 [0.074, 0.101] | 0.151 [0.127, 0.176] |
| CER, Whisper-large-v3-turbo ↓ | 0.120 [0.099, 0.144] | **0.058** [0.045, 0.073] | 0.127 [0.104, 0.153] | 0.171 [0.139, 0.202] |
| WER, Egyptian wav2vec2 ↓ | 0.181 [0.163, 0.199] | **0.154** [0.134, 0.176] | 0.257 [0.233, 0.283] | 0.332 [0.301, 0.364] |
| Speaker SIM (WavLM-large ECAPA) ↑ | — | **0.758** [0.744, 0.770] | 0.696 [0.679, 0.713] | 0.732 [0.713, 0.749] |
| UTMOS22 ↑ | 2.294 [2.234, 2.350] | **2.363** [2.312, 2.416] | 2.237 [2.175, 2.303] | 2.097 [2.038, 2.158] |
| UTMOSv2 ↑ | 2.481 [2.400, 2.560] | **2.455** [2.398, 2.509] | 2.232 [2.169, 2.295] | 2.187 [2.116, 2.258] |
| DNSMOS OVRL ↑ | 2.933 [2.886, 2.976] | **3.168** [3.131, 3.205] | 2.886 [2.828, 2.943] | 2.773 [2.713, 2.831] |
| Unintelligible rate (wav2vec2 CER > 0.5) ↓ | 0.000 | 0.006 [0.000, 0.018] | 0.006 [0.000, 0.018] | 0.047 [0.018, 0.082] |
| Generation RTF ↓ (descriptive) | — | **0.63** | 1.04 | 1.05 |

### Paired tests: Masry minus the other system on the same 170 items

- Bootstrap CI of the mean difference.
- Wilcoxon signed-rank p-values, Holm-adjusted over the 11 primary metrics × 2 comparisons in
  this group.

| Metric | vs base VoxCPM2 | Holm p | vs Habibi-TTS | Holm p |
|---|---|---|---|---|
| CER, wav2vec2 | **−0.065** [−0.088, −0.043] | < 1e-4 | +0.034 [+0.020, +0.050] | < 1e-4 |
| CER, Whisper | **−0.044** [−0.071, −0.017] | < 1e-4 | +0.068 [+0.048, +0.092] | < 1e-4 |
| WER, wav2vec2 | **−0.075** [−0.106, −0.044] | < 1e-4 | +0.102 [+0.078, +0.128] | < 1e-4 |
| Speaker SIM | −0.035 [−0.047, −0.023] | < 1e-4 | −0.061 [−0.073, −0.050] | < 1e-4 |
| UTMOS22 | **+0.139** [+0.082, +0.198] | 1e-4 | −0.127 [−0.195, −0.060] | 0.023 |
| UTMOSv2 | +0.045 [−0.038, +0.125] | 0.53 (n.s.) | −0.223 [−0.300, −0.144] | < 1e-4 |
| DNSMOS OVRL | **+0.113** [+0.060, +0.169] | 5e-4 | −0.283 [−0.328, −0.236] | < 1e-4 |
| Unintelligible rate | **−0.041** [−0.071, −0.012] | 0.025 | 0.000 [−0.018, +0.018] | 1.0 (n.s.) |

On all 256 common items, code-switch and normalization included, the direction and
significance of every row are the same. For example, CER wav2vec2 vs base is −0.060
[−0.078, −0.042], and vs Habibi-TTS +0.024 [+0.011, +0.039]. See `group == "common"` in the
CSVs.

## What this says

1. **The LoRA clearly improves Egyptian intelligibility over base VoxCPM2.**
   - CER falls from 0.151 to 0.087 with the Egyptian ASR, and Whisper agrees.
   - Clearly unintelligible outputs fall from 4.7% to 0.6%.
   - Predicted quality rises: UTMOS22 +0.14 and DNSMOS +0.11. UTMOSv2 does not move
     significantly.
   - Caveat: Masry's training corpora are not disclosed, so overlap with the Habibi/FLEURS
     test items cannot be ruled out (`docs/limitations.md`).
2. **Masry does not reach the specialised Habibi-TTS EGY model** on these items. Habibi-TTS:
   - is more intelligible (CER 0.052 vs 0.087, about the ground-truth ASR floor);
   - is closer to the prompt speaker (SIM 0.758 vs 0.696);
   - scores higher on all three MOS predictors;
   - is faster (RTF 0.63 vs 1.04).

   Caveats:
   - Habibi-TTS is in-domain on the Habibi EGY block.
   - It also leads on FLEURS (CER 0.035 vs 0.067) and blind robustness (0.094 vs 0.166).
   - VoxCPM had the benefit of `retry_badcase` and Habibi-TTS did not.
3. **The LoRA lowers speaker similarity relative to base**, by −0.035 on `common_clean` and
   −0.037 on `common`, both Holm p < 1e-4.
   - Per block:
     - Habibi EGY −0.044 and FLEURS −0.038 (both p ≤ 1e-4);
     - code-switch −0.040 (p = 0.005);
     - normalization −0.029 (n.s.);
     - robustness 0.588 vs 0.589 (a tie).
   - One explanation consistent with this is that the adapter pulls the voice toward its
     training speakers. That matters for voice cloning.
4. **Code-switching is not measurable with ASR here.**
   - Neither ASR writes English in Latin script.
   - CER on `blind_codeswitch` is 0.36–0.43 for every system: Habibi-TTS 0.359, Masry 0.400,
     base 0.433.
   - Whisper recall of the English words is 0.08–0.19, and no difference survives correction.
   - An "Arabic-only CER" in the first draft was invalid and has been withdrawn
     (`docs/review.md` #1).
   - Listeners preferred Masry on code-switch sentences; see the
     [multi-rater listening test](#primary-result-6-passing-raters).
5. **Numbers, dates and units (blind normalization block, n = 40).** The card's text normalizer
   is not published, so this tests raw digits.
   - Masry: best-variant CER 0.308, pass rate 17.5%.
   - Base: 0.381 and 7.5%.
   - Habibi-TTS: 0.340 and 7.5%.
   - Pass means best-variant CER ≤ 0.10, a *post-hoc* criterion.
   - None of the differences is significant, and all three systems are weak on raw digits.
6. **Robustness (blind, n = 30).**
   - CER: Habibi-TTS 0.094, Masry 0.166, base 0.294.
   - Masry's unintelligible rate is 3%, against 23% for base.
   - Masry vs base is not significant after Holm with n = 30. Habibi-TTS vs Masry is (CER
     Holm p = 0.02).
   - Short utterances (1–3 words) and repetitive text are the hardest types for all systems.
     These per-type numbers are exploratory (n = 2–6).
7. **Clone stress conditions** have n = 2–3 per condition. They are listed in `summary.csv`
   only, and no conclusion is drawn.

## Per-block CER (Egyptian wav2vec2, capped) ↓

| Block | n | Ground truth | Habibi-TTS | Masry | Base |
|---|---|---|---|---|---|
| Habibi EGY test | 100 | 0.058 | **0.046** | 0.070 | 0.128 |
| FLEURS ar_eg test | 40 | 0.043 | **0.035** | 0.067 | 0.104 |
| Blind robustness | 30 | — | **0.094** | 0.166 | 0.294 |
| Blind code-switch (ASR-limited, see 4) | 40 | — | 0.359 | 0.400 | 0.433 |
| Blind normalization (best variant) | 40 | — | 0.340 | **0.308** | 0.381 |

## Latency and memory (Masry, `scripts/benchmark_latency.py`)

Setup: 3 warm-ups, then 10 runs per length, at the same seed. TTFA is the time to the first
audio chunk from `generate_streaming`.

| Text | Audio | RTF (median) | Streaming TTFA (median) | Peak CUDA alloc |
|---|---|---|---|---|
| short (cs_16) | 3.4 s | 0.92 | 0.24 s | 5.9 GB |
| medium (cs_02) | 4.8 s | 1.01 | 0.27 s | 5.9 GB |
| long (rob_01) | 29.1 s | 0.97 | 0.34 s | 6.3 GB |
| short, `optimize=True` | 3.4 s | 0.91 | 0.15 s | 5.9 GB |
| medium, `optimize=True` | 4.8 s | 0.92 | 0.15 s | 5.9 GB |
| long, `optimize=True` | 26.2 s | 0.95 | 0.29 s | 6.2 GB |

- Model load takes 7.0 s with the low-memory loader.
- On an 8 GB laptop GPU, Masry runs at about real time. `torch.compile` (`optimize=True`)
  mostly helps time to first audio.
- Raw runs are in `results/latency/*.json`.

## Metric notes

- **CER/WER** follow the Arabic normalization in `src/masry_eval/textnorm.py`.
  - Per-item values are capped at 1.0, because Whisper sometimes loops on bad audio: one base
    item reached CER 41.7.
  - On `common_clean` the cap leaves the wav2vec2 means unchanged. It lowers the Whisper means
    from 0.176 to 0.127 for Masry and from 0.455 to 0.171 for base.
  - The uncapped values are in `per_item.csv` and `summary.csv`.
  - Whisper's floor on Habibi EGY is high (0.159), so the Egyptian wav2vec2 is the primary ASR.
- **SIM** is cosine similarity between WavLM-large ECAPA embeddings, using the Seed-TTS-eval
  checkpoint (sha256 verified). It is compared with the original, uncropped reference.
  - Our prompts are cross-utterance from 10 fixed speakers. Absolute values are therefore not
    comparable to the Habibi paper's 0.769.
  - The CIs ignore clustering by reference speaker.
- **MOS predictors** were trained on English or noise-suppression data. For Arabic they are
  indicative only.
  - Ground-truth Habibi audio scores below Habibi-TTS output, because the source recordings
    are noisy, real-world speech.

## Reproduce

```bash
bash scripts/run_all.sh testset generate gt evalenv habibi latency score aggregate
```

Every stage resumes from per-item outputs. Scorer model revisions are pinned in
`scripts/score.py`; generated audio is not committed.

## Sensitivity to test-text quality

The pilot listener found that many Habibi EGY texts are verbatim transcripts of spontaneous
speech (fillers, cut-off words, mid-clause fragments), and that FLEURS is read MSA (see
docs/limitations.md). `scripts/flag_text_quality.py` flags 45 of the 100 Habibi EGY items.
`scripts/sensitivity_text_quality.py` recomputes the headline metrics on each subset; the
full table is in `results/sensitivity_text_quality.csv`.

| Subset | n | CER w2v (Habibi / Masry / base) | SIM | UTMOS22 | DNSMOS OVRL |
|---|---|---|---|---|---|
| Well-formed Egyptian (clean Habibi + blind robustness) | 85 | 0.061 / 0.100 / 0.179 | 0.735 / 0.663 / 0.694 | 2.39 / 2.22 / 2.04 | 3.12 / 2.79 / 2.64 |
| Habibi EGY, clean texts | 55 | 0.043 / 0.064 / 0.116 | 0.771 / 0.705 / 0.752 | 2.36 / 2.25 / 2.12 | 3.17 / 2.87 / 2.73 |
| Habibi EGY, flagged texts | 45 | 0.051 / 0.078 / 0.142 | 0.784 / 0.733 / 0.774 | 2.32 / 2.25 / 2.11 | 3.23 / 2.97 / 2.88 |
| FLEURS (MSA) | 40 | 0.035 / 0.067 / 0.104 | 0.776 / 0.726 / 0.763 | 2.37 / 2.26 / 2.20 | 3.19 / 2.99 / 2.93 |
| All clean-reference items (headline) | 170 | 0.052 / 0.087 / 0.151 | 0.758 / 0.696 / 0.732 | 2.36 / 2.24 / 2.10 | 3.17 / 2.89 / 2.77 |

**The ranking does not change in any subset.**
- On CER, UTMOS22 and DNSMOS the order is Habibi-TTS > Masry > base everywhere.
- On SIM it is Habibi-TTS > base > Masry everywhere.
- On well-formed Egyptian text, Masry beats base on CER (−0.079, 95% CI [−0.116, −0.043]),
  UTMOS22 (+0.18) and DNSMOS (+0.15), and is behind base on SIM (−0.031). All paired
  p < 0.002.
- The Masry–base CER gap is about the same on clean and flagged Habibi texts (−0.052 vs −0.063).
- Masry stays behind Habibi-TTS on CER, SIM and DNSMOS in every subset. On UTMOS22 the
  Masry–Habibi gap is not significant within the Habibi EGY subsets (p = 0.28 and 0.50).

So the disfluent transcripts lower absolute scores slightly but do not drive the conclusions.
They do make those items unsuitable for human naturalness judgements, which is why the pilot
listening run was discarded.

## Test set v2: clean everyday Egyptian (50 sentences)

These are newly written everyday Egyptian sentences, proofread by a context-free LLM (see
docs/methodology.md). They use the same generation settings, seed scheme, reference rotation
and pinned scorers as v1. Outputs are in `results/v2/` (summary.csv, paired.csv, per_item.csv).
Values are means with 95% bootstrap CIs, n = 50.

| Metric | Habibi-TTS | Masry | Base VoxCPM2 |
|---|---|---|---|
| CER w2v (lower is better) | 0.038 [0.024, 0.054] | 0.101 [0.077, 0.128] | 0.147 [0.116, 0.181] |
| CER Whisper | 0.035 [0.023, 0.050] | 0.159 [0.118, 0.203] | 0.205 [0.159, 0.256] |
| SIM | 0.729 [0.708, 0.747] | 0.664 [0.634, 0.692] | 0.684 [0.659, 0.707] |
| UTMOS22 | 2.56 [2.45, 2.67] | 2.37 [2.24, 2.49] | 2.24 [2.10, 2.38] |
| DNSMOS OVRL | 3.12 [3.06, 3.18] | 2.71 [2.62, 2.80] | 2.55 [2.43, 2.68] |
| Unintelligible rate | 0 | 0 | 0 |
| RTF | 0.77 | 1.03 | 1.08 |

Paired tests use Wilcoxon, with Holm correction within this group.
- **Masry vs Habibi-TTS:** Habibi-TTS is better on every quality metric. CER w2v is +0.063
  (p_holm < 0.001), SIM −0.065 (p_holm < 0.001), DNSMOS −0.41 (p_holm < 0.001) and UTMOS22
  −0.19 (p_holm = 0.046).
- **Masry vs base:** Masry is better on CER (−0.046 for both ASRs), UTMOS22 (+0.13) and DNSMOS
  (+0.16), and worse on SIM (−0.020). Every comparison is nominally significant (p < 0.05),
  but **none survives Holm correction** at n = 50 (p_holm 0.06–0.19).

The direction matches v1. The Masry–base gap is smaller on these clean everyday sentences than
on the v1 well-formed subset. The v2 VoxCPM generation ran in resumable chunks, because the
memory watchdog kept stopping it under Windows memory pressure; outputs are per item and
atomic, so this does not affect the results.

### Power and pooled test: Masry vs base on clean Egyptian text

`scripts/power_masry_vs_base.py` answers two questions.

> **Pre-specified result:** on the v2 everyday set (n = 50), Masry vs base is **not
> significant after Holm** (p_holm 0.06–0.19), although every metric points the same way.
> The pooled analysis below is **post-hoc**: the pool was chosen *after* the everyday-set
> result was seen. Treat it as supporting evidence, not as a confirmatory test.

**Pooled clean set (post-hoc).** This combines the clean Egyptian items already generated: v2 everyday
(50), v1 blind robustness (30) and v1 Habibi EGY items without text flags (55), so n = 135.
FLEURS is excluded because it is MSA, and code-switch is excluded because its ASR references
are not usable. **On this set Masry vs base is significant on all five metrics after Holm**
(p_holm ≤ 1.4e-4):

| Metric | Masry − base |
|---|---|
| CER w2v | −0.067 |
| CER Whisper | −0.046 |
| UTMOS22 | +0.16 |
| DNSMOS OVRL | +0.15 |
| SIM | −0.027 (Masry worse) |

**Power on everyday sentences alone.** This resamples the v2 per-item differences and uses
Wilcoxon at 0.05/5.

| Everyday sentences | 50 | 100 | 150 | 200 |
|---|---|---|---|---|
| Power, worst of the 5 metrics | 26% | 60% | 81% | 92% |

So about 150–200 everyday sentences would confirm the Masry–base gap on everyday text alone.

## Listening test v2 (blind CMOS, one rater: anecdotal)

> Superseded by the [multi-rater result](#listening-test-final-multi-rater-result-portable-test-closed)
> below; kept for the record.

**Setup:** 22 trials on clean texts (`listening_test/plan.json`, seed 20261214), loudness-matched
and blind, with order and A/B side randomized per rater. The rater was the project owner (a
native Egyptian), on 2026-12-13, and took about 8 minutes. Answers are in
`results/listening_v2/`; the analysis is `scripts/analyze_listening_v2.py`.

**Attention checks:** passed (scores 0 and +1 on identical pairs).

CMOS runs from −3 to +3, and positive means Masry was preferred. The CI is a 95% bootstrap
over trials. The sign test drops ties.

| Comparison | Texts | n | Mean CMOS [95% CI] | Masry win / tie / loss | Sign p |
|---|---|---|---|---|---|
| Masry vs Habibi-TTS | all | 10 | **+1.2** [+0.2, +2.2] | 7 / 0 / 3 | 0.34 |
| | everyday | 5 | +1.6 [+0.2, +2.8] | 4 / 0 / 1 | 0.38 |
| | code-switch | 5 | +0.8 [−0.6, +2.2] | 3 / 0 / 2 | 1.00 |
| Masry vs base VoxCPM2 | all | 10 | +0.2 [−0.3, +0.7] | 3 / 5 / 2 | 1.00 |
| | everyday | 5 | 0.0 [−0.6, +0.6] | 1 / 3 / 1 | 1.00 |
| | code-switch | 5 | +0.4 [−0.4, +1.2] | 2 / 2 / 1 | 1.00 |

**What this shows:**
- This native listener preferred Masry over Habibi-TTS in 7 of 10 pairs. That is the opposite
  of every automated metric, which ranks Habibi-TTS first (CER, SIM, UTMOS22, DNSMOS).
- Masry and base were mostly judged equal.

**Limits:**
- One rater and 10 pairs per comparison, so this is **anecdotal**. No sign test is significant,
  and the bootstrap CI over trials ignores rater variance.
- The disagreement with the automated metrics is the main open question.
- Confirming it needs at least 3 native raters. The test takes about 10 minutes and can be
  exported with `scripts/export_listening.py`.

The rater left no free-text comments.

## Pronunciation issues reported by raters (portable listening test)

A native rater left free-text comments on 6 trials. For each one, the clips were re-checked
against the transcripts already produced by both ASRs (`results/scores_v2/asr_*`). A word counts
as divergent when **both** ASRs disagree with the text there. This is a pointer for listening,
not proof: ASR errors also happen on correct speech.

| Item | Rater comment (gist) | Masry | Other system |
|---|---|---|---|
| egy_daily_09 (vs base) | Masry better, but «أختي» sounded bad | «مجموع حلو قوي» blurred (whisper: «مجموعة حلوية») | base: «أختي الصغيرة» → «ختي الصجرة», «نجحت» → «نجحد/نلحد», «حلو قوي» lost |
| egy_daily_42 (vs base) | both bad; Masry less bad; «ميت» odd | «لبكره» → «أكرا/لأكرة»; «ميت جنيه» → «مية جنين» | base: «ميت جنيه لبكره» → «مية الدينية اللي بكرة» |
| egy_daily_39 (vs base) | bad | **«الأتوبيس» garbled and «لدرجة إني وقفت» largely skipped** (both ASRs) | base: «الأتوبيس» → «إتوفس», «إني وقفت» → «أنه قفت» |
| egy_daily_30 (vs Habibi) | both bad | «قريبة» → «رضة/رضقة»; «ومش» → «بمش» | Habibi: clean (spacing only) |
| egy_daily_26 (vs Habibi) | very bad | «ابقى ابعتلي» merged (minor) | Habibi: «ابقى» dropped (minor) |
| egy_daily_24 (vs Habibi) | both fine | «فاهم انت» → «مت / فهمت» (words swallowed) | Habibi: clean |

**Patterns in Masry:**
- Some words are swallowed or skipped mid-sentence (egy_daily_39, egy_daily_24).
- Some consonants come out wrong («قريبة», «بكره»).
- «ميت» (100) is read as «مية/100», which is acceptable.

**Patterns in base:** the word-initial and «ـت» consonants are distorted («ختي», «نجحد»).

Habibi-TTS was clean on the 3 items where the rater compared it, yet the rater rated those pairs as
ties. This agrees with the listeners' overall preference for Masry: intelligibility is not what
listeners are rewarding.

## Listening test: final multi-rater result (portable test, closed)

This section replaces the single-rater result above as the listening-test result.

### Method

- **Test:** the same 22 blind CMOS trials as listening test v2: 10 Masry vs base, 10 Masry vs
  Habibi-TTS (5 everyday + 5 code-switch each), and 2 attention checks. Each rater got their
  own random order and A/B sides.
- **Delivery:** one self-contained HTML page (`scripts/build_portable_listening.py`). Answers
  came back as codes and were decoded with `scripts/collect_listening.py`. R1 took the same
  trials on the local server version, and those answers were mapped onto the same trial codes.
- **Raters:** volunteer native Egyptian Arabic speakers, recruited by the project owner (R1).
- **Attention rule** (fixed before any external rater): |score| ≤ 1 on both identical pairs.
  One rater (R5) failed (+1, +2). This rater is excluded from the primary analysis and kept in the
  sensitivity analysis.
- **Stopping rule:** stop at N = 6 raters who pass attention. Honest note: this rule was set
  **mid-study, after rater 4 and before raters 5–7**. It was not pre-registered before data
  collection.
- **Statistics:**
  - Rater-level tests: one mean per rater, two-sided sign test and Wilcoxon signed-rank.
  - Holm correction across the 2 primary comparisons (overall vs Habibi-TTS, overall vs base).
  - CIs are a two-level bootstrap (raters, then trials within rater).
  - Positive CMOS means Masry was preferred (scale −3..+3).

### Primary result (6 passing raters)

| Comparison | Texts | Mean CMOS [95% CI] | Masry W/T/L (trials) | Raters favouring Masry | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| Masry vs Habibi-TTS | all | **+1.33** [+0.88, +1.82] | 45 / 11 / 4 | 6 of 6 | 0.031 | 0.063 |
| | everyday | +1.27 [+0.73, +1.87] | 21 / 8 / 1 | 6 of 6 | 0.031 | |
| | code-switch | +1.40 [+0.80, +1.97] | 24 / 3 / 3 | 6 of 6 | 0.031 | |
| Masry vs base | all | **+0.62** [+0.20, +1.03] | 32 / 16 / 12 | 6 of 6 | 0.031 | 0.063 |
| | everyday | +0.27 [−0.30, +0.80] | 15 / 7 / 8 | 3 of 5 (1 zero) | 0.375 | |
| | code-switch | +0.97 [+0.47, +1.50] | 17 / 9 / 4 | 6 of 6 | 0.031 | |

**Sensitivity (all 7 raters, including R5):**
- Masry vs Habibi-TTS: +1.39 [+0.97, +1.81], 7 of 7 raters, p = 0.016 (Holm 0.031).
- Masry vs base: +0.66 [+0.27, +1.07], 7 of 7 raters, p = 0.016 (Holm 0.031).
- Everyday sentences vs base: +0.43 [−0.17, +0.97], p = 0.19.

### Per rater (anonymized)

| Rater | Region | Headphones | Attention | vs Habibi-TTS | vs base | vs base, everyday | vs base, code-switch |
|---|---|---|---|---|---|---|---|
| R1 | — | — | 0, +1 ✓ | +1.2 | +0.2 | 0.0 | +0.4 |
| R2 | Cairo | yes | 0, 0 ✓ | +1.2 | +0.9 | +0.8 | +1.0 |
| R3 | Cairo | no | 0, 0 ✓ | +1.6 | +0.3 | −0.6 | +1.2 |
| R4 | other | no | 0, +1 ✓ | +0.7 | +0.4 | −0.2 | +1.0 |
| R5 | Cairo | yes | +1, +2 ✗ | +1.7 | +0.9 | +1.4 | +0.4 |
| R6 | other | yes | 0, 0 ✓ | +1.1 | +0.6 | +0.6 | +0.6 |
| R7 | other | yes | 0, 0 ✓ | +2.2 | +1.3 | +1.0 | +1.6 |

### Reading the result

1. **Masry vs Habibi-TTS:** every rater preferred Masry, by more than one scale point on
   average. The trial-level CI excludes 0 with a wide margin. This **contradicts every automated
   metric**: CER, SIM, UTMOS22 and DNSMOS all rank Habibi-TTS first. The automated proxies do
   not capture what native listeners prefer here.
2. **Masry vs base:** Masry is preferred overall (CI excludes 0), driven by the **code-switch**
   sentences (+0.97). On **everyday** Egyptian sentences the two are statistically
   indistinguishable (+0.27, CI includes 0).
3. **Significance:**
   - With 6 raters, the smallest possible two-sided rater-level p is 1/32 = 0.031, which is
     exactly what both comparisons reached (6/6 raters).
   - After Holm over the two primary comparisons this becomes **0.063**, so the primary result
     is **not significant at 0.05 after correction at the rater level**. This is a design floor
     of N = 6, not a sign of disagreement between raters.
   - The sensitivity analysis with 7 raters does pass Holm (0.031).
   - Report the direction as consistent (6/6) and the effect sizes with their CIs, and treat
     the rater-level significance as borderline.
4. **Limitations:**
   - Volunteer raters recruited by the project owner, and R1 is the project owner.
   - 10 trials per comparison per rater.
   - Mixed listening conditions (some raters used no headphones).
   - The stopping rule was set mid-study.

### Post-closure rater (R8, sensitivity only)

One more code arrived after the study closed. **The primary result above is unchanged.**
- **R8:** other region, no headphones, attention 0 and 0 (pass).
- **R8's scores:** Masry vs Habibi-TTS +1.4, Masry vs base −0.1. On the base comparison, R8
  scored everyday −0.8 and code-switch +0.6.

| Set | Masry vs Habibi-TTS | Masry vs base | vs base, everyday | vs base, code-switch |
|---|---|---|---|---|
| Primary (6 passing) | +1.33 [+0.88, +1.82], 6/6 | +0.62 [+0.20, +1.03], 6/6 | +0.27 [−0.30, +0.80] | +0.97 [+0.47, +1.50] |
| 6 passing + R8 (7) | +1.34 [+0.93, +1.77], 7/7, p = 0.016 | +0.51 [+0.09, +0.96], 6/7, p = 0.13 | +0.11 [−0.54, +0.69] | +0.91 [+0.46, +1.40] |
| All 8 (incl. R5) | +1.39 [+1.00, +1.80], 8/8, p = 0.008 | +0.56 [+0.15, +0.97], 7/8, p = 0.07 | +0.27 [−0.38, +0.88] | +0.85 [+0.37, +1.32] |

Adding R8 changes no direction and no CI's relation to 0:
- Masry vs Habibi-TTS is stronger.
- Masry vs base overall stays positive, but R8 is the first rater not to favour Masry, so the
  rater-level sign test weakens.
- Everyday sentences vs base remain a tie.


### Second submission from a passing rater (not a new rater)

On 2026-12-14 one more code arrived. It is a **second attempt by R3**
(taken about 2 hours after R3's first attempt, with headphones this time). It is not counted as a
new rater, and the primary result is unchanged.
- It **fails the attention rule** (−3 and 0 on the identical pairs), so it would be excluded
  even as a new rater.
- For the record, its scores: Masry vs Habibi-TTS +0.7 (everyday −0.2, code-switch +1.6);
  Masry vs base +0.9 (everyday −0.6, code-switch +2.4). R3's first attempt: +1.6 and +0.3.
- Same direction as R3's first attempt on every comparison except everyday sentences vs
  Habibi-TTS, and much more extreme scores (many ±3), consistent with the failed check.
