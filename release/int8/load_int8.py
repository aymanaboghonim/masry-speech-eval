"""Load Masry-Speech-merged-int8 (torchao int8 weight-only, stored as safetensors).

Needs only: voxcpm==2.0.3, torch (tested 2.15.0), torchao (tested 0.18.0),
safetensors.

    from load_int8 import load_int8
    model = load_int8("path/to/Masry-Speech-merged-int8")       # a voxcpm.VoxCPM object
    wav = model.generate(text="، إزيك يا حبيبي، عامل إيه النهارده؟", cfg_value=1.5,
                         inference_timesteps=10)

How it works: the VoxCPM2 model is built on the GPU in bf16 (random weights), the same
Linear layers as in the checkpoint are turned into torchao Int8Tensor weights, and the
saved int8 weights, scales and the remaining bf16 weights are then loaded from
`model.int8.safetensors` (no pickle). The AudioVAE comes from `audiovae.pth` (weights_only).
Peak GPU memory while loading is about the size of the bf16 model (~5 GB); after loading the
weights take ~3.0 GB.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn


def _keep(m: nn.Module, fqn: str) -> bool:
    return isinstance(m, nn.Linear) and not fqn.startswith("audio_vae") and m.out_features % 8 == 0


def _from_local_int8(cls, path, optimize=False, training=False, device=None, lora_config=None):
    from safetensors import safe_open
    from torchao.prototype.safetensors.safetensors_support import unflatten_tensor_state_dict
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    from voxcpm.model import voxcpm2 as m
    from voxcpm.modules.minicpm4.model import MiniCPMLongRoPE

    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        config = m.VoxCPMConfig.model_validate_json(f.read())
    tokenizer = m.LlamaTokenizerFast.from_pretrained(path)
    vae_cfg = getattr(config, "audio_vae_config", None)
    audio_vae = m.AudioVAEV2(config=vae_cfg) if vae_cfg else m.AudioVAEV2()
    ckpt = torch.load(os.path.join(path, "audiovae.pth"), map_location="cpu", weights_only=True)
    vae_sd = ckpt.get("state_dict", ckpt)

    dtype = m.get_dtype(config.dtype)
    dev = device or "cuda"
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(dev):
            model = cls(config, tokenizer, audio_vae, None, device=dev)
    finally:
        torch.set_default_dtype(prev)
    model = model.to(dtype)
    model.audio_vae = model.audio_vae.to(torch.float32)
    # RoPE buffers are not in the checkpoint: compute them on the CPU in fp32 as upstream does.
    for mod in model.modules():
        if isinstance(mod, MiniCPMLongRoPE):
            with torch.device("cpu"):
                ref = MiniCPMLongRoPE(mod.config)
            for name, buf in ref.named_buffers(recurse=False):
                new = buf.to(dtype) if buf.is_floating_point() else buf
                setattr(mod, name, new.to(getattr(mod, name).device))

    quantize_(model, Int8WeightOnlyConfig(), filter_fn=_keep)
    torch.cuda.empty_cache()

    st = os.path.join(path, "model.int8.safetensors")
    with safe_open(st, framework="pt", device=dev) as f:
        metadata = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 (safe_open is not a dict)
    sd, leftover = unflatten_tensor_state_dict(tensors, metadata)
    if leftover:
        raise RuntimeError(f"unexpected tensors in {st}: {list(leftover)[:5]}")
    sd.update({f"audio_vae.{k}": v for k, v in vae_sd.items()})
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    if unexpected or any(not k.startswith("audio_vae.") and "lora" not in k for k in missing):
        raise RuntimeError(
            f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    model.audio_vae = model.audio_vae.to(torch.float32)
    return model.to(dev).eval().optimize(disable=not optimize)


def load_int8(path: str, device: str = "cuda"):
    """Return a ``voxcpm.VoxCPM`` whose TTS model is the int8 checkpoint in ``path``."""
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        if json.load(f).get("architecture", "").lower() != "voxcpm2":
            raise ValueError("not a VoxCPM2 checkpoint")
    orig = VoxCPM2Model.__dict__["from_local"]
    VoxCPM2Model.from_local = classmethod(_from_local_int8)
    try:
        return VoxCPM(
            voxcpm_model_path=path,
            zipenhancer_model_path=None,
            enable_denoiser=False,
            optimize=False,
            device=device,
        )
    finally:
        VoxCPM2Model.from_local = orig
