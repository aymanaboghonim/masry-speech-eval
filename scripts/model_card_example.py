"""The Masry-Speech model-card inference example (revision dadd931), verbatim except where noted.

Purpose: setup audit (docs/setup_audit.md). Deviations are marked ``# AUDIT:``.

Usage:
    uv run python scripts/model_card_example.py [--low-memory]

``--low-memory`` wraps model construction in masry_eval.loading.low_memory_init. Without it
the upstream loader needs ~13-14 GB of host RAM (audit finding #1).
"""

import argparse
import contextlib
import json
import os

import soundfile as sf
from huggingface_hub import snapshot_download
from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm import LoRAConfig

ap = argparse.ArgumentParser()
ap.add_argument("--low-memory", action="store_true")
ap.add_argument("--out", default="results/model_card/output_egyptian.wav")
args = ap.parse_args()

# 1. Download Base Model and LoRA Adapter
repo_id = "MLOpsMENA/Masry-Speech"
# AUDIT: card uses "OpenBMB/VoxCPM2"; that casing creates a second 4.96 GB cache entry (#3).
base_model_path = snapshot_download("openbmb/VoxCPM2")
# AUDIT: card downloads everything, incl. optimizer.pth (#4).
lora_dir = snapshot_download(
    repo_id, allow_patterns=["lora_weights.safetensors", "lora_config.json", "config.json"]
)

with open(os.path.join(lora_dir, "lora_config.json"), encoding="utf-8") as f:
    lora_cfg_dict = json.load(f)
lora_cfg = LoRAConfig(**lora_cfg_dict.get("lora_config", lora_cfg_dict))

# 2. Load Model
ctx = contextlib.nullcontext()
if args.low_memory:
    from masry_eval.loading import low_memory_init

    ctx = low_memory_init("cuda")
with ctx:
    model = VoxCPM.from_pretrained(
        hf_model_id=base_model_path,
        load_denoiser=False,
        optimize=False,
        lora_config=lora_cfg,
        lora_weights_path=lora_dir,
    )

# 3. Synthesize Speech (prepend "، " as a soft onset buffer for clean speech start)
text = "، تخيل لو صحيت الصبح ولقيت العالم كله ساكت تماماً، مفيش صوت عربيات، ولا دوشة في الشارع، كأن الزمن وقف فجأة وكل الناس اختفوا."  # noqa: E501  (verbatim from the card)

audio_waveform = model.generate(
    text=text,
    reference_wav_path=None,
    cfg_value=1.5,
    normalize=False,
)

# 4. Save Audio (Native 48 kHz Mono)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
sf.write(args.out, audio_waveform, model.tts_model.sample_rate)
print(f"Audio saved successfully to {args.out}! sr={model.tts_model.sample_rate}")
