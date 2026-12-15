---
license: apache-2.0
language:
  - ar
  - en
base_model: MLOpsMENA/Masry-Speech-merged
base_model_relation: quantized
pipeline_tag: text-to-speech
library_name: voxcpm
tags:
  - text-to-speech
  - tts
  - egyptian-arabic
  - voxcpm2
  - int8
  - torchao
extra_gated_prompt: "By requesting access to Masry-Speech, you agree to use this model responsibly and adhere to ethical AI guidelines."
extra_gated_fields:
  Name: text
  Company or Affiliation: text
  Intended Use: text
  I agree to use this model ethically and avoid harmful voice generation: checkbox
---

# Masry-Speech (merged, int8 weight-only)

[MLOpsMENA/Masry-Speech-merged](https://huggingface.co/MLOpsMENA/Masry-Speech-merged) with
every `nn.Linear` outside the AudioVAE stored as int8 (torchao `Int8WeightOnlyConfig`,
per-row scales; 435 layers). Activations stay bf16. Saved as **safetensors** (torchao's
tensor-subclass flattening, no pickle). For GPUs where the bf16 model is too large, or to
download 2.8 GB instead of 5.0 GB.

All numbers below come from a community evaluation of Masry-Speech; code, data and full
results: [masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval).

| | |
|---|---|
| Source | `MLOpsMENA/Masry-Speech-merged` (bf16, sha256 `42b292b4…c7fc`) |
| Quantization | torchao 0.18.0 `Int8WeightOnlyConfig`, all `nn.Linear` outside `audio_vae` with `out_features % 8 == 0` (435 layers) |
| Weights | `model.int8.safetensors`, 2.45 GB (int8 weights + scales + the remaining bf16 tensors), sha256 `dcc653512c7085bcb49456ff409849ce1aa6ac4f0d3523bbfeb28caaea1954f0` |
| Other files | `audiovae.pth`, `config.json`, tokenizer: unchanged from the base |
| Loader | `load_int8.py` (this repo): needs only `voxcpm==2.0.3`, `torch`, `torchao`, `safetensors` (tested with torch 2.15.0, torchao 0.18.0) |
| How it was made | `scripts/build_int8_safetensors.py` in [masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval) |

## Quick start

Accept the access terms on this page first, then log in (`hf auth login`).

```python
import sys
import soundfile as sf
from huggingface_hub import snapshot_download

path = snapshot_download("MLOpsMENA/Masry-Speech-merged-int8")
sys.path.insert(0, path)
from load_int8 import load_int8

model = load_int8(path)  # a voxcpm.VoxCPM object
wav = model.generate(
    text="، إزيك يا حبيبي، عامل إيه النهارده؟",  # leading "، " as in our evaluation
    reference_wav_path="ref.wav",  # optional voice prompt
    cfg_value=1.5,
    inference_timesteps=10,
    retry_badcase=True,
)
sf.write("out.wav", wav, model.tts_model.sample_rate)
```

The stock `VoxCPM(...)` constructor cannot read this file (it expects a bf16
`model.safetensors`, which this repo deliberately does not contain); use `load_int8` (about
100 lines, worth reading before you run it).

## Quality and cost

The int8 checkpoint reproduces the evaluated int8 variant exactly: on 5 test sentences with
the same seeds, audio generated after loading this file is **sample-for-sample identical** to
audio from quantizing the bf16 model in memory. That variant was evaluated on 175 sentences
(RTX 3070 Laptop 8 GB; paired tests vs merged bf16, Wilcoxon, Holm-corrected):

| | merged bf16 | **int8** |
|---|---|---|
| CER, Egyptian wav2vec2 ↓ | 0.169 | 0.163 (n.s.) |
| CER, Whisper ↓ | 0.199 | 0.209 (n.s.) |
| Speaker similarity ↑ | 0.665 | 0.667 (n.s.) |
| UTMOS22 ↑ | 2.32 | 2.33 (n.s.) |
| DNSMOS ↑ | 2.79 | 2.79 (n.s.) |
| Peak GPU memory during generation (allocated) | 6.1 GB | **4.2 GB** |
| Download | 4.96 GB | **2.82 GB** (incl. AudioVAE) |
| RTF ↓ | **0.90** | 1.51 |

- **No measurable quality loss**, but **slower** than bf16 on this GPU (weight-only int8
  dequantizes on the fly in eager mode; RTF 1.29–1.51 across our runs). Use it for memory or
  download size, not for speed. Not listening-tested on its own.
- Loading this file: 10 s, 3.0 GB of weights on the GPU, 3.8 GB peak allocated while
  generating (5 sentences). While loading, the model skeleton is first built in bf16 on the
  GPU (about 5 GB) and then replaced by the int8 weights, so a card needs room for that briefly.
  Only tested on an 8 GB card, not yet on a 4–6 GB one.
- int4 (torchao, group 128) was also tested: it degrades every metric and is not offered.
- vLLM-Omni does not load this file; for fast serving use the bf16 merged checkpoint with the
  vLLM-Omni recipe in [MLOpsMENA/Masry-Speech-merged](https://huggingface.co/MLOpsMENA/Masry-Speech-merged).

## Known issues (inherited from the LoRA)

- Words are sometimes swallowed or skipped mid-sentence; some consonants come out wrong.
- Numbers and abbreviations: there is no Egyptian text normalizer; write numbers as words.
- English words inside Arabic (code-switching) are the hardest part for every system tested.
- Automatic metrics only partly agree with listeners; judge by ear for your use case.

## License and responsible use

- Base and LoRA are Apache-2.0, so this quantized merge is Apache-2.0. Keep both upstream notices.
- Access uses the same gate and terms as Masry-Speech.
- The training data of VoxCPM2 and of Masry-Speech is not described on their cards.
- Follow the upstream terms: no impersonation or fraud; label AI-generated audio.
- Cloning a real person's voice needs that person's consent.

## Credits

- **Base model:** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), by OpenBMB.
- **Egyptian LoRA:** [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech), by MLOpsMENA.
- **Community evaluation, merge, quantization and vLLM-Omni recipe:** Ayman Aboghonim, a member
  of the MLOpsMENA community ([masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval)).
