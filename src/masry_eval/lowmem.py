"""Low-host-RAM, bit-exact replacement for ``VoxCPM2Model.from_local`` (voxcpm 2.0.3).

Upstream (voxcpm/model/voxcpm2.py, ``VoxCPM2Model.from_local``) builds the 2B model on the
CPU in fp32 (~9 GB), casts it to bf16, loads the 4.6 GB checkpoint into host RAM and only
then moves to the GPU: ~13-14 GB peak host RAM (docs/setup_audit.md #1).

This function performs the *same operations in the same order* with two changes:

1. the model is constructed with the default dtype set to the config dtype (bf16), on the
   CPU, so no fp32 copy of the weights ever exists. All non-persistent buffers (RoPE
   caches etc.) are still computed on the CPU exactly as upstream, then cast to bf16 by the
   same ``model.to(dtype)`` call.
2. the model is moved to the GPU *before* the checkpoint is read, so host RAM holds either
   the model or the checkpoint, never both.

Parameters come from the checkpoint either way; ``scripts/verify_low_memory.py`` checks that
every parameter and buffer is bit-identical to the upstream loader.

Adapted from voxcpm (Apache-2.0, https://github.com/OpenBMB/VoxCPM).
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

import torch

VOXCPM_VERSION = "2.0.3"


def from_local_lowmem(
    cls,
    path: str,
    optimize: bool = True,
    training: bool = False,
    device: str | None = None,
    lora_config=None,
):
    from voxcpm.model import voxcpm2 as m

    if training:  # keep upstream semantics for training; not used by this harness
        return _UPSTREAM_FROM_LOCAL.__func__(cls, path, optimize, training, device, lora_config)

    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        config = m.VoxCPMConfig.model_validate_json(f.read())
    tokenizer = m.LlamaTokenizerFast.from_pretrained(path)
    audio_vae_config = getattr(config, "audio_vae_config", None)
    # AudioVAE: built exactly as upstream (default fp32, CPU).
    audio_vae = m.AudioVAEV2(config=audio_vae_config) if audio_vae_config else m.AudioVAEV2()
    st_path = os.path.join(path, "audiovae.safetensors")
    pth_path = os.path.join(path, "audiovae.pth")
    if os.path.exists(st_path) and m.SAFETENSORS_AVAILABLE:
        vae_state_dict = m.load_file(st_path, device="cpu")
    else:
        ckpt = torch.load(pth_path, map_location="cpu", weights_only=True)
        vae_state_dict = ckpt.get("state_dict", ckpt)

    # Change 1: construct in the target dtype (CPU) instead of fp32.
    prev = torch.get_default_dtype()
    torch.set_default_dtype(m.get_dtype(config.dtype))
    try:
        model = cls(config, tokenizer, audio_vae, lora_config, device=device)
    finally:
        torch.set_default_dtype(prev)
    model = model.to(m.get_dtype(model.config.dtype))  # same call as upstream
    model.audio_vae = model.audio_vae.to(torch.float32)  # same call as upstream

    # Change 2: move to the device before materialising the checkpoint in host RAM.
    model = model.to(model.device)

    sd_path = os.path.join(path, "model.safetensors")
    if os.path.exists(sd_path) and m.SAFETENSORS_AVAILABLE:
        print(f"[masry_eval.lowmem] loading {sd_path}", file=sys.stderr)
        state_dict = m.load_file(sd_path)
    else:
        ckpt = torch.load(
            os.path.join(path, "pytorch_model.bin"), map_location="cpu", weights_only=True
        )
        state_dict = ckpt.get("state_dict", ckpt)
    for k, v in vae_state_dict.items():
        state_dict[f"audio_vae.{k}"] = v
    model.load_state_dict(state_dict, strict=False)  # same call as upstream
    del state_dict, vae_state_dict
    return model.to(model.device).eval().optimize(disable=not optimize)


_UPSTREAM_FROM_LOCAL = None


@contextmanager
def patched_from_local():
    """Temporarily route ``VoxCPM2Model.from_local`` (used by ``voxcpm.VoxCPM``) to
    :func:`from_local_lowmem`. Refuses to run on an unverified voxcpm version."""
    global _UPSTREAM_FROM_LOCAL
    from importlib.metadata import version

    from voxcpm.model.voxcpm2 import VoxCPM2Model

    v = version("voxcpm")
    if v != VOXCPM_VERSION:
        raise RuntimeError(
            f"lowmem loader verified for voxcpm=={VOXCPM_VERSION}, found {v}; re-run "
            "scripts/verify_low_memory.py and update VOXCPM_VERSION"
        )
    _UPSTREAM_FROM_LOCAL = VoxCPM2Model.__dict__["from_local"]
    VoxCPM2Model.from_local = classmethod(from_local_lowmem)
    try:
        yield
    finally:
        VoxCPM2Model.from_local = _UPSTREAM_FROM_LOCAL
