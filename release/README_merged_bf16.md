---
license: apache-2.0
language:
  - ar
  - en
base_model:
  - openbmb/VoxCPM2
  - MLOpsMENA/Masry-Speech
base_model_relation: merge
pipeline_tag: text-to-speech
library_name: voxcpm
tags:
  - text-to-speech
  - tts
  - egyptian-arabic
  - voxcpm2
  - merged-lora
  - vllm
  - vllm-omni
extra_gated_prompt: "By requesting access to Masry-Speech, you agree to use this model responsibly and adhere to ethical AI guidelines."
extra_gated_fields:
  Name: text
  Company or Affiliation: text
  Intended Use: text
  I agree to use this model ethically and avoid harmful voice generation: checkbox
---

# Masry-Speech (merged, bf16)

Egyptian Arabic text-to-speech: the [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech)
LoRA **folded into** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), so it loads as
a plain VoxCPM2 checkpoint: no LoRA code, no adapter files. This repo also has a recipe for
serving it with vLLM-Omni on an 8 GB GPU. A smaller int8 version is in
[MLOpsMENA/Masry-Speech-merged-int8](https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8).

All numbers below come from a community evaluation of Masry-Speech; code, data and full
results: [masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval).

| | |
|---|---|
| Base | `openbmb/VoxCPM2` @ `7936080b41163874f38610f46f438e2c0757f9fd` |
| LoRA | `MLOpsMENA/Masry-Speech` @ `dadd9311a2d7694e77883f57e24f8a3aec91d302` (r = 32, alpha = 32, LM + DiT q/k/v/o, 192 layers) |
| Merge | `W' = bf16(W + (alpha/r) · B @ A)`, computed in fp32, all 192 pairs merged |
| Weights | `model.safetensors`, 4.58 GB, sha256 `42b292b4ad041f86310ce7882a7a65b5bd62821a42e82247693903393f53c7fc` |
| Other files | unchanged from the base (`audiovae.pth`, `config.json`, tokenizer) |
| How it was made | `scripts/merge_lora.py` in [masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval) |

## Quick start

Accept the access terms on this page first, then log in (`hf auth login`).

### With voxcpm (PyTorch)

```python
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM
import soundfile as sf

path = snapshot_download("MLOpsMENA/Masry-Speech-merged")
model = VoxCPM(voxcpm_model_path=path, enable_denoiser=False, optimize=False)
wav = model.generate(
    text="، إزيك يا حبيبي، عامل إيه النهارده؟", cfg_value=1.5, inference_timesteps=10
)
sf.write("out.wav", wav, model.tts_model.sample_rate)
```

### With vLLM-Omni (faster, bf16, 8 GB with a patch)

Setup (install, one-file patch, 8 GB config): [`vllm-omni/HOWTO_vllm_omni_8GB.md`](https://huggingface.co/MLOpsMENA/Masry-Speech-merged/blob/main/vllm-omni/HOWTO_vllm_omni_8GB.md)
(opens after you accept the terms; also [on GitHub](https://github.com/aymanaboghonim/masry-speech-eval/blob/main/release/HOWTO_vllm_omni_8GB.md)).

```bash
VOXCPM2_CPU_STAGE=1 vllm serve /path/to/masry-speech-merged --omni \
  --deploy-config vllm-omni/vllm_omni_voxcpm2_8gb.yaml --host 0.0.0.0 --port 8000

HOST=$(hostname -I | awk '{print $1}')   # this machine's IP
REF=$(base64 -w0 ref.wav)   # a short clip of the voice to use
curl -s http://$HOST:8000/v1/audio/speech -H 'Content-Type: application/json' -o out.wav -d @- <<EOF
{"model": "/path/to/masry-speech-merged", "input": "، إزيك يا حبيبي، عامل إيه النهارده؟",
 "voice": "default", "response_format": "wav", "ref_audio": "data:audio/wav;base64,$REF"}
EOF
```

## Merged vs LoRA: what changes

- **Same quality.** On 175 test sentences, the merged model and the original LoRA are
  statistically indistinguishable on all five automatic metrics (CER with two ASR models,
  speaker similarity, UTMOS22, DNSMOS; all Holm p = 1).
- **Not bit-identical.** Rounding happens once instead of per LoRA branch, so individual samples
  differ slightly, as with any re-run.
- **Faster:** RTF 0.90 vs 1.04 on an RTX 3070 Laptop (8 GB), because the LoRA branches are gone.
- **Simpler:** one directory, works with any VoxCPM2 runtime, including vLLM-Omni.

## Usage (voxcpm)

```python
from voxcpm import VoxCPM
import soundfile as sf

model = VoxCPM(
    voxcpm_model_path="path/to/masry-speech-merged", enable_denoiser=False, optimize=False
)
wav = model.generate(
    text="، إزيك يا حبيبي، عامل إيه النهارده؟",  # leading "، " as in our evaluation
    reference_wav_path="ref.wav",  # optional voice prompt
    cfg_value=1.5,
    inference_timesteps=10,
    retry_badcase=True,
)
sf.write("out.wav", wav, model.tts_model.sample_rate)
```

- `voxcpm` 2.0.3 can peak above 7 GB of host RAM while loading. A fix is proposed upstream
  (OpenBMB/VoxCPM#485); the evaluation repo has a bit-exact workaround (`src/masry_eval/lowmem.py`).

## Measured (RTX 3070 Laptop, 8 GB, PyTorch eager, batch 1)

| | Value |
|---|---|
| Weights on GPU | 5.1 GB |
| Peak allocated during generation | 5.9–6.1 GB |
| RTF | 0.90 |
| Streaming time to first audio | 0.26 s |
| Load time | ~12 s |

Quality (175 items, mean): CER (Egyptian wav2vec2) 0.169, CER (Whisper) 0.199, SIM 0.665,
UTMOS22 2.32, DNSMOS 2.79. Listening test of the original LoRA (6 native raters, blind CMOS):
preferred over Habibi-TTS (+1.33) and over base VoxCPM2 (+0.62); the advantage over the base is
mostly on code-switched sentences. Full details: `docs/results.md` in the evaluation repo.

## Less GPU memory: int8 weight-only

Every `nn.Linear` outside the AudioVAE quantized to int8 (torchao `Int8WeightOnlyConfig`,
per-row; 435 layers); activations stay bf16. Ready-made int8 weights (2.8 GB download, with a
loader) are in [MLOpsMENA/Masry-Speech-merged-int8](https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8).
Or quantize this checkpoint at load time:

```python
import torch.nn as nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from voxcpm import VoxCPM

model = VoxCPM(
    voxcpm_model_path="path/to/masry-speech-merged", enable_denoiser=False, optimize=False
)


def keep(m, fqn):  # the 435 layers we evaluated (skips the AudioVAE and the 2-output stop head)
    return isinstance(m, nn.Linear) and not fqn.startswith("audio_vae") and m.out_features % 8 == 0


quantize_(model.tts_model, Int8WeightOnlyConfig(), filter_fn=keep)
```

Paired tests vs merged bf16 (175 sentences, RTX 3070 Laptop 8 GB; Wilcoxon, Holm-corrected):

| | merged bf16 | **int8** | (int4, rejected) |
|---|---|---|---|
| CER, Egyptian wav2vec2 ↓ | 0.169 | 0.163 (n.s.) | 0.228 (worse, p < 1e-6) |
| CER, Whisper ↓ | 0.199 | 0.209 (n.s.) | 0.256 (worse) |
| Speaker similarity ↑ | 0.665 | 0.667 (n.s.) | 0.598 (worse) |
| UTMOS22 ↑ | 2.32 | 2.33 (n.s.) | 1.95 (worse) |
| DNSMOS ↑ | 2.79 | 2.79 (n.s.) | 2.51 (worse) |
| Peak GPU memory (allocated) | 6.1 GB | **4.2 GB** | 3.3 GB |
| RTF ↓ | **0.90** | 1.51 | 1.30 |

- **No measurable quality loss**, but **~1.7× slower** than bf16 on this GPU (weight-only int8
  dequantizes on the fly in eager mode). Use it for memory, not for speed.
- int4 (torchao, group 128) degrades every metric and is not offered.
- Tested with torch 2.15.0 + torchao 0.18.0. Either way the bf16 model is on the GPU briefly
  while loading (about 5 GB). Only tested on an 8 GB card, not yet on a 4–6 GB one.

## Faster serving: vLLM-Omni on an 8 GB GPU

With a small config and one source patch, this checkpoint runs on vLLM-Omni on an 8 GB GPU in
bf16: **175/175 sentences OK, RTF 0.27 (3.3× faster than PyTorch bf16), streaming time to first
audio 0.22 s, peak 7.2 GB on the device**. Automatic metrics are equal or better than PyTorch
bf16. In a small blind listening test (vLLM-Omni vs PyTorch bf16, 6 raters passing the attention
checks), listeners heard no difference: 4 native adults CMOS +0.04 [−0.27, +0.35], all 6 −0.08
[−0.39, +0.22]; indicative only.

Note: our config also set `quantization: fp8`, but vLLM-Omni 0.34.0 quantizes no layer of this
model (its LM uses plain `torch.nn.Linear`; the server log says `Quantizing 0 layers`), so these
results are for bf16 weights. There is no fp8 variant of this checkpoint.

Recipe, patch and config: [`vllm-omni/`](https://huggingface.co/MLOpsMENA/Masry-Speech-merged/tree/main/vllm-omni) (`HOWTO_vllm_omni_8GB.md`,
`vllm_omni_8gb.patch`, `vllm_omni_voxcpm2_8gb.yaml`). On a 16–24 GB card use the upstream
config; no patch needed.

## Known issues (inherited from the LoRA)

- Words are sometimes swallowed or skipped mid-sentence; some consonants come out wrong.
- Numbers and abbreviations: there is no Egyptian text normalizer; write numbers as words.
- English words inside Arabic (code-switching) are the hardest part for every system tested.
- Automatic metrics only partly agree with listeners; judge by ear for your use case.

## License and responsible use

- Base and LoRA are Apache-2.0, so this merge is Apache-2.0. Keep both upstream notices.
- Access uses the same gate and terms as Masry-Speech.
- The training data of VoxCPM2 and of Masry-Speech is not described on their cards.
- Follow the upstream terms: no impersonation or fraud; label AI-generated audio.
- Cloning a real person's voice needs that person's consent.

## Credits

- **Base model:** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), by OpenBMB.
- **Egyptian LoRA:** [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech), by MLOpsMENA.
- **Community evaluation, merge, quantization and vLLM-Omni recipe:** Ayman Aboghonim, a member
  of the MLOpsMENA community ([masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval)).
