---
# DRAFT model card (not published). Needs MLOpsMENA's agreement before upload.
license: apache-2.0
language: [ar]
base_model:
  - openbmb/VoxCPM2
  - MLOpsMENA/Masry-Speech
pipeline_tag: text-to-speech
tags: [tts, egyptian-arabic, voxcpm2, int8, torchao]
---

# Masry-Speech (merged, int8 weight-only)

The merged Masry-Speech checkpoint (see `README_merged_bf16.md`) with every `nn.Linear` outside
the AudioVAE quantized to int8 (torchao `Int8WeightOnlyConfig`, per-row; 435 layers).
Activations stay bf16. For GPUs with **4–6 GB** where the bf16 model does not fit.

## Quality and cost (175 sentences, RTX 3070 Laptop 8 GB, paired tests vs merged bf16)

| | merged bf16 | **int8** | (int4, rejected) |
|---|---|---|---|
| CER, Egyptian wav2vec2 ↓ | 0.169 | 0.163 (n.s.) | 0.228 (worse, p < 1e-6) |
| CER, Whisper ↓ | 0.199 | 0.209 (n.s.) | 0.256 (worse) |
| Speaker similarity ↑ | 0.665 | 0.667 (n.s.) | 0.598 (worse) |
| UTMOS22 ↑ | 2.32 | 2.33 (n.s.) | 1.95 (worse) |
| DNSMOS ↑ | 2.79 | 2.79 (n.s.) | 2.51 (worse) |
| Peak GPU memory (allocated) | 6.1 GB | **4.2 GB** | 3.3 GB |
| Checkpoint | 4.96 GB | **2.82 GB** | 1.82 GB |
| RTF ↓ | **0.90** | 1.51 | 1.30 |

- **No measurable quality loss** (Wilcoxon, Holm-corrected, all n.s.).
- **~1.7× slower** than bf16 on this GPU: weight-only int8 dequantizes on the fly in eager mode.
  Use it for memory, not for speed.
- int4 (torchao, group 128) degrades every metric and is not offered.

## Usage

Recommended: quantize at load time from the merged bf16 checkpoint (a few seconds, no pickled
weights to trust, works across torchao versions):

```python
import torch.nn as nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from voxcpm import VoxCPM

model = VoxCPM(voxcpm_model_path="path/to/masry-speech-merged",
               enable_denoiser=False, optimize=False)
keep = lambda m, fqn: isinstance(m, nn.Linear) and not fqn.startswith("audio_vae")
quantize_(model.tts_model, Int8WeightOnlyConfig(), filter_fn=keep)

wav = model.generate(text="، إزيك يا حبيبي، عامل إيه النهارده؟",
                     reference_wav_path="ref.wav",
                     cfg_value=1.5, inference_timesteps=10, retry_badcase=True)
```

Tested with torch 2.14 + torchao 0.18.0 (`scripts/quant_smoke.py` in the evaluation repo).
Loading still goes through bf16 on the CPU first; the GPU only ever holds the int8 weights if
the model is quantized before moving to the GPU (to verify on a 4 GB card; we only tested 8 GB).

## Known issues, license

Same as the merged model: swallowed words, no number normalizer, code-switching is hard;
Apache-2.0 (base and LoRA); unknown training-data provenance; no impersonation; label AI audio.

## Credits

- **Base model:** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), by OpenBMB.
- **Egyptian LoRA:** [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech), by MLOpsMENA.
- **Evaluation, merge, quantization and vLLM-Omni recipe:** Ayman Aboghonim (published under
  the MLOpsMENA organization).
