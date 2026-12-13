# Results: Masry-Speech vs base VoxCPM2 vs Habibi-TTS (Egyptian Arabic)

- **Run date:** 2026-12-13.
- **Hardware:** one RTX 3070 Laptop GPU (8 GB) under WSL2.
- **How it was produced:** every number here comes from `results/summary.csv` and
  `results/paired.csv`, written by `bash scripts/run_all.sh score aggregate`.
- **Setup:** see `docs/methodology.md` for the test set, prompts and metric definitions, and
  `docs/limitations.md` for the caveats. Read both before quoting anything here.

## Systems

| System | What it is | Settings |
|---|---|---|
| `masry` | `openbmb/VoxCPM2` @ `7936080b` + LoRA `MLOpsMENA/Masry-Speech` @ `dadd9311` | Model-card settings: cfg 1.5, 10 steps, `"، "` prefix |
| `voxcpm2_base` | The same model and process with the LoRA disabled | Same settings |
| `habibi_tts` | Habibi-TTS Specialized EGY (F5-TTS, 100k steps), habibi-tts 0.1.3 | Package defaults: nfe 32, cfg 2.0, sway −1 |
| `ground_truth` | The real recordings, Habibi EGY and FLEURS ar_eg test only | — |

All three systems clone the same reference prompt for each item, with the same per-item
seed.
- Habibi-TTS also gets the reference transcript, which F5-TTS requires.
- Habibi-TTS was skipped for the 6 items whose reference is cropped to 2–4 s, because no
  transcript exists for the cropped audio.
- The **common** group is the 256 items that every system produced. Use it for cross-system
  means.

## Headline: common items (n = 256 per system)

Each cell is the mean with a 95% bootstrap CI (2000 resamples).
- ↓ means lower is better.
- CER and WER are capped at 1.0 per item; see "Metric notes".
- The ground-truth column covers only the 140 Habibi + FLEURS items, so treat it as a
  reference point, not a competitor.

| Metric | Ground truth (n=140) | Habibi-TTS | **Masry** | Base VoxCPM2 |
|---|---|---|---|---|
| CER, Egyptian wav2vec2 ↓ | 0.054 [0.047, 0.061] | **0.150** [0.128, 0.172] | 0.175 [0.153, 0.196] | 0.235 [0.209, 0.260] |
| CER, Whisper-large-v3-turbo ↓ | 0.120 [0.099, 0.144] | **0.148** [0.128, 0.169] | 0.205 [0.182, 0.230] | 0.256 [0.228, 0.286] |
| WER, Egyptian wav2vec2 ↓ | 0.181 [0.163, 0.199] | **0.269** [0.241, 0.296] | 0.352 [0.325, 0.379] | 0.422 [0.393, 0.451] |
| Speaker SIM (WavLM-large ECAPA) ↑ | — | **0.738** [0.726, 0.750] | 0.677 [0.663, 0.691] | 0.714 [0.700, 0.727] |
| UTMOS22 ↑ | 2.294 [2.234, 2.350] | **2.425** [2.377, 2.470] | 2.301 [2.246, 2.359] | 2.155 [2.104, 2.207] |
| UTMOSv2 ↑ | 2.481 [2.400, 2.560] | **2.444** [2.396, 2.493] | 2.217 [2.161, 2.275] | 2.190 [2.132, 2.248] |
| DNSMOS OVRL ↑ | 2.933 [2.886, 2.976] | **3.132** [3.099, 3.166] | 2.856 [2.811, 2.900] | 2.724 [2.674, 2.768] |
| Unintelligible rate (wav2vec2 CER > 0.5) ↓ | 0.000 | **0.047** [0.023, 0.074] | 0.062 [0.035, 0.094] | 0.121 [0.082, 0.160] |
| Duration outlier rate ↓ | — | 0.008 | 0.020 | 0.031 |
| Generation RTF ↓ | — | **0.73** | 1.05 | 1.10 |

### Paired tests: Masry minus the other system on the same items (common group)

- Bootstrap CI of the mean difference.
- Wilcoxon signed-rank p-values, Holm-adjusted across all 34 tests with a defined p-value in the group (every metric × both comparisons).

| Metric | vs base VoxCPM2 | Holm p | vs Habibi-TTS | Holm p |
|---|---|---|---|---|
| CER, wav2vec2 | **−0.060** [−0.078, −0.042] | < 1e-4 | +0.024 [+0.011, +0.039] | < 1e-4 |
| CER, Whisper | **−0.051** [−0.075, −0.029] | < 1e-4 | +0.058 [+0.040, +0.077] | < 1e-4 |
| WER, wav2vec2 | **−0.069** [−0.093, −0.046] | < 1e-4 | +0.084 [+0.060, +0.108] | < 1e-4 |
| Speaker SIM | −0.037 [−0.047, −0.026] | < 1e-4 | −0.061 [−0.071, −0.051] | < 1e-4 |
| UTMOS22 | **+0.145** [+0.092, +0.201] | < 1e-4 | −0.125 [−0.183, −0.063] | 0.004 |
| UTMOSv2 | +0.027 [−0.042, +0.095] | 1.0 (n.s.) | −0.227 [−0.295, −0.158] | < 1e-4 |
| DNSMOS OVRL | **+0.131** [+0.088, +0.181] | < 1e-4 | −0.277 [−0.318, −0.235] | < 1e-4 |
| Unintelligible rate | **−0.059** [−0.098, −0.023] | 0.032 | +0.016 [−0.008, +0.043] | 1.0 (n.s.) |

## What this says

1. **The LoRA clearly improves Egyptian intelligibility over base VoxCPM2.**
   - It cuts CER by about a quarter (0.235 → 0.175 with the Egyptian ASR; Whisper agrees).
   - It halves the unintelligible-output rate (12.1% → 6.2%).
   - It raises predicted quality (UTMOS22 +0.15, DNSMOS +0.13).
   - All of these hold after Holm correction.
2. **Masry does not beat the specialised Habibi-TTS EGY model** on this set. Habibi-TTS:
   - is more intelligible (CER 0.150 vs 0.175);
   - is closer to the prompt speaker (SIM 0.738 vs 0.677);
   - scores higher on all three MOS predictors;
   - is faster (RTF 0.73 vs 1.05) on this GPU.

   Caveat: Habibi-TTS is in-domain. The Habibi EGY test items and their prompts come from
   the same corpus family it was trained on, though not from its training split. That
   favours it on the `habibi_egy` block. It still leads on FLEURS and the blind blocks,
   except the normalization block (item 5).
3. **The LoRA costs speaker similarity.** Masry's SIM is lower than the base model's on
   every block (−0.037 overall, all p < 1e-4 except robustness).
   - One explanation consistent with this is that the adapter pulls the voice toward its
     training speakers.
   - This matters for voice cloning, and the model card should mention it.
4. **Code-switching is hard for all systems, and it is the hardest block to measure.**
   - The Egyptian wav2vec2 cannot write Latin script, and Whisper in Arabic mode
     transliterates English. So the plain CER on `blind_codeswitch` (0.36–0.43) is mostly
     an ASR artefact.
   - On the Arabic-only CER (English words removed from both sides) the three systems are
     not distinguishable: Masry vs base +0.001, Holm p = 1.0.
   - Whisper recall of the English words is low everywhere: Masry 0.19, base 0.09,
     Habibi-TTS 0.08. Masry's lead there is not significant after correction.
   - So the evidence neither supports nor refutes the claim that Masry handles code-switching
     better. It needs human listening.
5. **Numbers, dates and units (blind normalization block, n = 40).**
   - Masry reads 17.5% of items acceptably (best-variant CER ≤ 0.10). Base and Habibi-TTS
     each manage 7.5%.
   - The difference is not significant (n = 40; Holm p = 1.0). All three systems are weak
     here.
6. **Robustness (blind, n = 30).**
   - Masry beats base on CER (0.166 vs 0.294) and on unintelligible rate (3% vs 23%).
     These are not significant after Holm with n = 30.
   - Habibi-TTS is best (CER 0.094).
   - The worst types for every system are short utterances (1–3 words) and repetitive
     text; the per-type numbers are in `summary.csv` under `robustness:*`.
7. **Clone conditions (n = 2–3 per condition)** are too small to support conclusions, so the
   numbers are in `summary.csv` only. The one consistent pattern is that Masry's SIM drops
   with a 2 s reference (0.31) more than the base model's does (0.50).

## Per-block CER (Egyptian wav2vec2, capped) ↓

| Block | n | Ground truth | Habibi-TTS | Masry | Base |
|---|---|---|---|---|---|
| Habibi EGY test | 100 | 0.058 | **0.046** | 0.070 | 0.128 |
| FLEURS ar_eg test | 40 | 0.043 | **0.035** | 0.067 | 0.104 |
| Blind code-switch | 40 | — | **0.359** | 0.400 | 0.433 |
| Blind normalization (best variant) | 40 | — | 0.340 | **0.308** | 0.381 |
| Blind robustness | 30 | — | **0.094** | 0.166 | 0.294 |

On FLEURS, Masry vs base is −0.037 [−0.087, −0.002], which is not significant after Holm.
The Habibi EGY block is where the LoRA's gain is clearest (−0.057, Holm p < 1e-4).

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

## Metric notes (read before comparing with other papers)

- **CER/WER** follow the Arabic normalization in `src/masry_eval/textnorm.py`.
  - Per-item values are capped at 1.0 for the means. Whisper sometimes loops on bad audio:
    one item reached CER 41.7. The uncapped values are in the `*_uncapped` columns of
    `per_item.csv`.
  - The ASR floors are in the ground-truth column. Whisper's floor on Habibi EGY (0.159) is
    high, so the Egyptian wav2vec2 is the primary ASR.
- **SIM** is cosine similarity between WavLM-large ECAPA embeddings, using the Seed-TTS-eval
  checkpoint: the same model family as the Habibi paper's SIM. Each output is compared with
  the original, uncropped reference recording of its prompt speaker. Our prompts differ from
  the paper's (cross-utterance, 10 fixed speakers), so absolute values are not comparable to
  the paper's 0.769.
- **MOS predictors** were trained on English or noise-suppression data. For Arabic they are
  indicative only.
  - Ground-truth Habibi audio scores *below* Habibi-TTS output on UTMOS22 and DNSMOS.
  - The source recordings are noisy, real-world speech, so "higher than ground truth" does
    not mean "better than human".
- **Duration outlier** means seconds per normalized character are more than 2× or less than
  0.5× the median over all synthetic outputs.

## Reproduce

```bash
bash scripts/run_all.sh testset generate gt evalenv habibi latency score aggregate
```

Every stage resumes from per-item outputs, and the scorer model revisions are pinned in
`scripts/score.py`.
