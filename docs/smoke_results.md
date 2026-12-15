# Phase A smoke test results

Run `results/smoke/20261213T120242Z_smoke` (metrics.json + resolved config committed; audio is local only).

- Base `openbmb/VoxCPM2@7936080b`, LoRA `MLOpsMENA/Masry-Speech@dadd9311`, bf16, `optimize=False`,
  `cfg_value=1.5`, `inference_timesteps=10`, `normalize=False`, prefix `"، "`, seed 1234, after one warm-up run.
- RTX 3070 Laptop 8 GB (WSL2). The external HDMI display was attached: the device already showed
  1163 MiB used before loading.
- LoRA: 384 tensors loaded, **0 skipped**. Load time 29.4 s (low-memory path). Output 48 kHz mono.

| case | audio s | wall s | RTF | torch peak alloc MiB | torch peak reserved MiB | device used MiB (nvidia-smi) |
|---|---|---|---|---|---|---|
| a_short | 3.0 | 3.4 | 1.10 | 5495 | 5576 | 6907 |
| b_codeswitch | 3.7 | 3.6 | 0.98 | 5495 | 5686 | 7011 |
| b_codeswitch_base (LoRA off) | 4.5 | 4.6 | 1.04 | 5497 | 5588 | 6920 |
| c_long (~120 words) | 34.1 | 35.9 | 1.05 | 6366 | 7232 | 7552 |
| d_clone_full (7.7 s ref) | 3.7 | 5.7 | 1.56 | 5727 | 6246 | 6628 |
| d_clone_4s (4 s ref) | 3.7 | 3.7 | 1.01 | 5650 | 5738 | 6126 |
| e_numbers_raw | 5.0 | 4.9 | 0.99 | 5607 | 5684 | 6071 |

No NaNs and no clipping in any output; peak levels 0.29–0.93.

## Observations (objective only; listening tests came later, see [results.md](results.md))

- **Fits in 8 GB with the display attached**, but the 34 s paragraph peaked at 7.2 GB reserved
  and ~7.5 GB device-wide, leaving ~0.6 GB headroom. Longer single utterances, or batch/parallel
  generation, may need the display moved off the NVIDIA GPU.
- **RTF ≈ 1.0** (real time, not faster) on this laptop GPU with `optimize=False`. The card's
  "low latency" claim is not shown at this setting; `optimize=True` (torch.compile) and streaming
  time-to-first-audio are to be measured in phase B.
- `d_clone_full` wall time includes encoding the reference (first call); the 4 s reference
  ran at RTF 1.01.
- `e_numbers_raw`: 5.0 s of audio for a sentence with 4 numbers, which suggests digits may be
  skipped or read in compressed form. Needs listening. The card's Egyptian normalizer is not
  published (setup audit #2).
- LoRA vs base on the same code-switch sentence: 3.7 s vs 4.5 s duration, and the base output is
  much louder (peak 0.93 vs 0.41). The adapter clearly changes the output; quality is judged by listening/ASR.
