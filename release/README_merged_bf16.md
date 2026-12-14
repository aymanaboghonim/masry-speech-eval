---
# DRAFT model card (not published). Needs MLOpsMENA's agreement before upload.
license: apache-2.0
language: [ar]
base_model:
  - openbmb/VoxCPM2
  - MLOpsMENA/Masry-Speech
pipeline_tag: text-to-speech
tags: [tts, egyptian-arabic, voxcpm2, merged-lora]
---

# Masry-Speech (merged, bf16)

Egyptian Arabic text-to-speech: the [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech)
LoRA **folded into** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), so it loads as
a plain VoxCPM2 checkpoint: no LoRA code, no adapter files.

| | |
|---|---|
| Base | `openbmb/VoxCPM2` @ `7936080b41163874f38610f46f438e2c0757f9fd` |
| LoRA | `MLOpsMENA/Masry-Speech` @ `dadd9311a2d7694e77883f57e24f8a3aec91d302` (r = 32, alpha = 32, LM + DiT q/k/v/o, 192 layers) |
| Merge | `W' = bf16(W + (alpha/r) · B @ A)`, computed in fp32, all 192 pairs merged |
| Weights | `model.safetensors`, 4.58 GB, sha256 `42b292b4ad041f86310ce7882a7a65b5bd62821a42e82247693903393f53c7fc` |
| Other files | unchanged from the base (`audiovae.pth`, `config.json`, tokenizer) |
| How it was made | `scripts/merge_lora.py` in [masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval) |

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
- Faster serving: vLLM-Omni, see `HOWTO_vllm_omni_8GB.md`.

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
mostly on code-switched sentences. Full details: evaluation repo, `docs/results.md`.

## Known issues (inherited from the LoRA)

- Words are sometimes swallowed or skipped mid-sentence; some consonants come out wrong.
- Numbers and abbreviations: there is no Egyptian text normalizer; write numbers as words.
- English words inside Arabic (code-switching) are the hardest part for every system tested.
- Automatic metrics only partly agree with listeners; judge by ear for your use case.

## License and responsible use

- Base and LoRA are Apache-2.0, so this merge is Apache-2.0. Keep both upstream notices.
- The training data of VoxCPM2 and of Masry-Speech is not described on their cards.
- Follow the upstream terms: no impersonation or fraud; label AI-generated audio.
- Cloning a real person's voice needs that person's consent.

## Credits

- **Base model:** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), by OpenBMB.
- **Egyptian LoRA:** [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech), by MLOpsMENA.
- **Evaluation, merge, quantization and vLLM-Omni recipe:** Ayman Aboghonim (published under
  the MLOpsMENA organization).
