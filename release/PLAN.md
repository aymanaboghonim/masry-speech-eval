# Release status of the ready-to-run Masry-Speech variants (published 2026-12-14)

| What | Where | Status |
|---|---|---|
| Merged bf16 checkpoint | [MLOpsMENA/Masry-Speech-merged](https://huggingface.co/MLOpsMENA/Masry-Speech-merged) | Public, gated with automatic approval |
| int8 checkpoint (safetensors) | [MLOpsMENA/Masry-Speech-merged-int8](https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8) | Public, gated with automatic approval |
| vLLM-Omni 8 GB recipe (how-to, patch, config) | `vllm-omni/` in the merged repo, and [HOWTO_vllm_omni_8GB.md](HOWTO_vllm_omni_8GB.md) here | Public |
| Model-card PR (evaluation results, tested setup, known issues) | [MLOpsMENA/Masry-Speech, discussion 2](https://huggingface.co/MLOpsMENA/Masry-Speech/discussions/2) | Open (checked 2026-12-15) |
| Evaluation repo | [aymanaboghonim/masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval) | Public |

Both checkpoints use the same access form and terms as Masry-Speech.

## Contents

| Repo | Contents | Download | Loads with |
|---|---|---|---|
| `Masry-Speech-merged` | `model.safetensors` (bf16, 4.58 GB), `audiovae.pth`, config, tokenizer, `vllm-omni/`; card = [README_merged_bf16.md](README_merged_bf16.md) | 4.96 GB | stock `voxcpm`; vLLM-Omni with the patch |
| `Masry-Speech-merged-int8` | `model.int8.safetensors` (2.45 GB), `load_int8.py`, `audiovae.pth`, config, tokenizer; card = [README_int8.md](README_int8.md) | 2.82 GB | the included `load_int8.py` only |

## Not published, and why

- **fp8:** there is no fp8 checkpoint. vLLM-Omni 0.34.0's paged LM for VoxCPM2 uses plain
  `nn.Linear` layers, so the `quantization: fp8` setting we used earlier quantized 0 layers and
  the model ran in bf16. See [docs/results_quant.md](../docs/results_quant.md).
- **int4:** all metrics were significantly worse.
- **GGUF:** llama.cpp does not support VoxCPM2's LM + DiT + AudioVAE architecture.

## Decisions

- Both checkpoints are under the MLOpsMENA org. The cards credit OpenBMB (base), MLOpsMENA
  (LoRA) and Ayman Aboghonim (evaluation, merge, quantization, vLLM-Omni recipe).
- int8 ships as safetensors weights with a loader, not as a pickled torchao `.pt` file.
- No reference voice clip is shipped with either checkpoint.

## Still open

1. Review of the model-card PR by the Masry-Speech maintainers.
2. Proposing the vLLM-Omni patch upstream; for now it is only in the merged repo and here.
3. Testing the int8 checkpoint on a 4–6 GB GPU; it was only tested on an 8 GB one.
4. More raters for vLLM-Omni vs PyTorch bf16. The current result is indicative only: 6 raters
   passing the attention checks (4 native adults: CMOS +0.04 [−0.27, +0.35]; all 6: −0.08
   [−0.39, +0.22]), no audible difference found.
