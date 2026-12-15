# Deployment experiments: merged LoRA and weight-only quantization

- **Run date:** 2026-12-14, one RTX 3070 Laptop GPU (8 GB) under WSL2, same harness and
  generation settings as the main evaluation (cfg 1.5, 10 steps, `"، "` prefix,
  `retry_badcase`, per-item seeds and reference prompts).
- **Generated tables:** `docs/results_quant_tables.md` (from `results/quant/report.json`,
  written by `scripts/quant_report.py`). Every number below comes from there.
- **Reproduce:** `bash scripts/run_phase2.sh` (resumable; see the header of that script).

## What was built

1. **Merged checkpoint** (`scripts/merge_lora.py`): the Masry-Speech LoRA (r = 32, alpha = 32,
   on the LM and DiT q/k/v/o projections, 192 layers) folded into VoxCPM2's weights,
   `W' = bf16(W + (alpha/r) · B @ A)` computed in fp32. Streamed tensor by tensor on the CPU
   (< 1 GB RAM, about one minute), same key set/layout as the base checkpoint: a 4.58 GB
   `model.safetensors` that loads with stock `voxcpm` and no LoRA code. The merge asserts
   192 merged layers = 192 LoRA pairs.
2. **Weight-only quantization** of every `nn.Linear` outside the AudioVAE with torchao 0.18:
   - int8: `Int8WeightOnlyConfig` (per-row), 435 layers;
   - int4: `Int4WeightOnlyConfig(group_size=128, int4_packing_format="tile_packed_to_4d")`,
     432 layers (torch's built-in tinygemm kernel; the default "plain" format needs the
     external mslk kernels, which are not installed).
3. **Test set:** 175 clean items in three subsets: 50 everyday Egyptian sentences (`daily`),
   85 plain-Arabic items (`clean`: Habibi EGY items not flagged for text quality + the blind
   robustness set), 40 code-switch sentences (`codeswitch`). Built by
   `scripts/build_quant_set.py`.
4. **Reference system:** the original unmerged LoRA outputs for the same 175 items (same text,
   seed and reference prompt) from the main runs, linked by `scripts/link_lora_reference.py`
   and scored identically (`masry_lora`).

## Results (175 items each)

| System | CER w2v ↓ | CER Whisper ↓ | SIM ↑ | UTMOS22 ↑ | DNSMOS ↑ | RTF ↓ | Peak VRAM (alloc) | Checkpoint |
|---|---|---|---|---|---|---|---|---|
| LoRA, unmerged (reference) | 0.169 | 0.204 | 0.665 | 2.34 | 2.78 | 1.04 | — | 4.58 GB + LoRA |
| **Merged bf16** | 0.169 | 0.199 | 0.665 | 2.32 | 2.79 | **0.90** | 6.1 GB | 4.96 GB* |
| **Merged int8** | **0.163** | 0.209 | **0.667** | 2.33 | 2.79 | 1.51 | **4.2 GB** | **2.82 GB*** |
| Merged int4 | 0.228 | 0.256 | 0.598 | 1.95 | 2.51 | 1.30 | 3.3 GB | 1.82 GB* |

\* size of the saved state dict (bf16 state dict includes the AudioVAE; measured in the smoke runs).

Paired tests vs merged bf16 on the same 175 items (Wilcoxon signed-rank, Holm over 15 tests):

| System | CER w2v | CER Whisper | SIM | UTMOS22 | DNSMOS |
|---|---|---|---|---|---|
| LoRA, unmerged | +0.000 (n.s.) | +0.005 (n.s.) | +0.000 (n.s.) | +0.023 (n.s.) | −0.005 (n.s.) |
| int8 | −0.006 (n.s.) | +0.010 (n.s.) | +0.002 (n.s.) | +0.015 (n.s.) | +0.004 (n.s.) |
| int4 | **+0.059** (p < 1e-6) | **+0.056** (p < 1e-5) | **−0.067** (p < 1e-17) | **−0.37** (p < 1e-18) | **−0.28** (p < 1e-12) |

Published checkpoints: [merged bf16](https://huggingface.co/MLOpsMENA/Masry-Speech-merged) and
[int8](https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8) (safetensors; its audio is
sample-for-sample identical to the int8 variant above on 5 test sentences).

## What this says

1. **Merging is lossless in practice.** The merged checkpoint is statistically
   indistinguishable from the unmerged LoRA on every metric (all differences ≤ 0.005 CER,
   Holm p = 1). It is not bit-identical: the LoRA path rounds `B @ A · x` to bf16 separately,
   the merge rounds once, and sampling then diverges (per-layer error vs an fp32 reference is
   the same for both, 0.106 on outputs of magnitude ~39). It is also **faster** (RTF 0.90 vs
   1.04) because the LoRA branches disappear.
2. **int8 is free quality-wise.** No metric moves (all n.s., differences within ±0.01 CER and
   ±0.02 MOS). It saves ~2 GB of VRAM (peak 4.2 vs 6.1 GB allocated) and 43% of checkpoint
   size, but is **~1.7× slower** (RTF 1.51 vs 0.90): torchao's weight-only int8 dequantizes on
   the fly and this laptop GPU has no fast int8 GEMM path for it in eager mode.
3. **int4 is not acceptable for this model.** Every metric degrades significantly: CER +0.06
   (about +35% relative), speaker similarity −0.07, UTMOS22 −0.37, DNSMOS −0.28. It halves VRAM
   (3.3 GB) and checkpoint size (1.8 GB) and is still slower than bf16 (RTF 1.30), and its
   streaming time-to-first-audio is the worst (0.78 s vs 0.26 s).
4. **Recommendation:** for serving, **vLLM-Omni** (bf16 weights) is the
   fastest option found and scores at least as well (section below). Within plain PyTorch,
   deploy the **merged bf16** checkpoint where 7–8 GB of VRAM is available (fastest PyTorch
   path, identical quality). Use **int8** where memory is the constraint
   (≈ 4–5 GB cards) and real-time speed is not; avoid int4 unless quality-aware methods
   (GPTQ/AWQ-style calibration, or keeping the DiT in higher precision) are evaluated first.

## vLLM-Omni (bf16 weights), full 175 items

**Correction (2026-12-14): these runs used bf16 weights, not fp8.** The config set
`quantization: fp8`, but the server logs show `Quantizing 0 layers` and `Online quantization
... took 0.00 seconds`: vLLM-Omni 0.34.0's VoxCPM2 model builds its LM from plain `torch.nn.Linear`
layers, which vLLM's quantization does not touch, so the flag had no effect. The numbers are
vLLM-Omni with bf16 weights, the CPU-stage patch and the small KV-cache/`max_model_len` config.
The system id `masry_vllm_omni_fp8` in the result files is kept for traceability.
Confirmation (same day, no `quantization` key at all):
the server loaded the model with the same `Model loading took 4.5 GiB` (peak 6.6 GB on the
device); our host-memory watchdog then stopped it before generation, because the load needs
~13 GB of Windows commit on this 16 GB laptop.

Same 175 texts and reference prompts, served by vLLM-Omni 0.34.0 with bf16 weights on the
same 8 GB GPU (setup and workarounds: `docs/limitations.md`). 175/175 OK.

| System | CER w2v ↓ | CER Whisper ↓ | SIM ↑ | UTMOS22 ↑ | DNSMOS ↑ | RTF ↓ | TTFA | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| PyTorch merged bf16 | 0.169 | 0.199 | 0.665 | 2.32 | 2.79 | 0.90 | 0.26 s | 6.1 GB allocated |
| **vLLM-Omni (bf16 weights)** | **0.147** | **0.172** | 0.669 | **2.48** | **2.96** | **0.27** | 0.22 s | 7.2 GB whole device |

Paired vs merged bf16 (Wilcoxon, Holm over all 20 tests): CER w2v −0.022 (Holm p = 0.045),
CER Whisper −0.027 (n.s.), SIM +0.005 (n.s.), **UTMOS22 +0.16 (p < 1e-4), DNSMOS +0.17
(p < 1e-5)**. Everyday sentences gain most (CER w2v 0.049 vs 0.099).

Reading this carefully:
- vLLM-Omni is **3.3× faster** (RTF 0.27 vs 0.90) and **no worse on any metric**; on the two
  MOS predictors and one CER it is significantly better.
- The gain is not a precision effect (both sides use bf16 weights). vLLM-Omni is a different implementation: its own sampler
  (deterministic LM decoding, seed 42 for every request, instead of our per-item seeds and the
  PyTorch path's `retry_badcase`), its own decode/VAE path and 48 kHz output. Any of these can
  move the automatic metrics. We did not isolate which one does.
- Listening (2026-12-14): a small blind A/B test (24 trials per rater, vLLM-Omni vs PyTorch bf16,
  CMOS −3..+3, positive = vLLM-Omni preferred). 7 raters took it; 6 passed both attention checks
  (one was excluded for rating two identical clips 2 points apart):
  - native adults (4 raters): **+0.04 [−0.27, +0.35]**, W/T/L 33/35/28;
  - all 6 passing raters (adds 2 raters outside that group): −0.08 [−0.39, +0.22],
    W/T/L 47/50/47;
  No audible difference. Indicative only: few raters, most without headphones.
- It needs the whole 8 GB card plus two local workarounds; a 16–24 GB card is the supported
  setup.

## Caveats

- One GPU, one run per system; RTF/TTFA depend on this laptop GPU, eager mode, batch size 1.
- Quality metrics are automatic proxies (ASR CER, WavLM SIM, UTMOS22, DNSMOS). The main study
  showed native listeners can disagree with them; no listening test was run on the int8 and
  int4 models.
- int8/int4 are weight-only (activations stay bf16); the AudioVAE is not quantized.
- Code-switch CER (~0.4 for every system) mostly reflects ASR limits on English words, as in
  the main results.
