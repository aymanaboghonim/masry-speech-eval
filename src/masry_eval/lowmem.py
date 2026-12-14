"""Low-host-RAM, bit-exact replacement for ``VoxCPM2Model.from_local`` (voxcpm 2.0.3).

Upstream (voxcpm/model/voxcpm2.py, ``VoxCPM2Model.from_local``) builds the 2B model on the
CPU in fp32 (~9 GB), casts it to bf16, loads the 4.6 GB checkpoint into host RAM and only
then moves to the GPU: ~13-14 GB peak host RAM (docs/setup_audit.md #1).

This function performs the *same operations in the same order* with two changes:

1. the model is constructed directly on the GPU with the default dtype set to the config
   dtype (bf16), so neither an fp32 copy nor a CPU copy of the weights ever exists; host
   RAM only ever holds the checkpoint.
2. the non-persistent RoPE buffers (not in the checkpoint) are recomputed on the CPU in
   fp32 exactly as upstream computes them, cast with the same ``.to(dtype)``, and copied to
   the GPU, because CUDA trig differs from CPU trig by up to 1 bf16 ulp.
3. the checkpoint is streamed tensor by tensor into the parameters (same ``copy_`` that
   ``load_state_dict`` performs), so host RAM never holds the whole 4.6 GB checkpoint.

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

    # Change 1: construct directly in the target dtype on the target device (no fp32 copy,
    # no full CPU copy). Moving a CPU-built 2B model with ``.to("cuda")`` fails under WSL2
    # with a spurious CUDA OOM at ~4 GB, while constructing on the device works.
    dtype = m.get_dtype(config.dtype)
    dev = device if device is not None else "cuda"
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(dev):
            model = cls(config, tokenizer, audio_vae, lora_config, device=device)
    finally:
        torch.set_default_dtype(prev)
    model = model.to(dtype)  # same call as upstream
    model.audio_vae = model.audio_vae.to(torch.float32)  # same call as upstream

    # Change 2: non-persistent buffers computed at construction (RoPE inv_freq/cos/sin) are
    # not in the checkpoint. Upstream computes them on the CPU in fp32 and then casts with
    # ``model.to(dtype)``; CUDA trig differs by up to 1 bf16 ulp, so recompute them exactly
    # as upstream does (CPU, fp32 default dtype) and copy them in.
    _recompute_rope_buffers_on_cpu(model, dtype)
    model = model.to(model.device)

    sd_path = os.path.join(path, "model.safetensors")
    if os.path.exists(sd_path) and m.SAFETENSORS_AVAILABLE:
        # Change 3: stream the checkpoint tensor by tensor instead of materialising all
        # 4.6 GB in host RAM (under WSL2 guest RAM counts against the Windows commit limit).
        print(f"[masry_eval.lowmem] streaming {sd_path}", file=sys.stderr)
        _stream_load_(model, sd_path, vae_state_dict)
    else:
        ckpt = torch.load(
            os.path.join(path, "pytorch_model.bin"), map_location="cpu", weights_only=True
        )
        state_dict = ckpt.get("state_dict", ckpt)
        for k, v in vae_state_dict.items():
            state_dict[f"audio_vae.{k}"] = v
        model.load_state_dict(state_dict, strict=False)  # same call as upstream
        del state_dict
    del vae_state_dict
    return model.to(model.device).eval().optimize(disable=not optimize)


def _recompute_rope_buffers_on_cpu(model, dtype) -> int:
    from voxcpm.modules.minicpm4.model import MiniCPMLongRoPE

    n = 0
    for mod in model.modules():
        if isinstance(mod, MiniCPMLongRoPE):
            with torch.device("cpu"):
                ref = MiniCPMLongRoPE(mod.config)  # upstream construction: CPU, fp32
            for name, buf in ref.named_buffers(recurse=False):
                target = getattr(mod, name)
                new = buf.to(dtype) if buf.is_floating_point() else buf
                setattr(mod, name, new.to(target.device))
            n += 1
    if n == 0:
        raise RuntimeError("no MiniCPMLongRoPE modules found; voxcpm internals changed")
    return n


@torch.no_grad()
def _stream_load_(model, sd_path: str, vae_state_dict: dict) -> None:
    """Equivalent of ``model.load_state_dict({**ckpt, **audio_vae.*}, strict=False)``.

    ``load_state_dict`` copies each checkpoint tensor into the matching parameter/buffer with
    ``param.copy_(input)`` (dtype cast included) and ignores unknown keys when
    ``strict=False``; shape mismatches raise. This does the same, one tensor at a time.
    """
    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))

    def put(key, tensor):
        t = targets.get(key)
        if t is None:
            return
        if t.shape != tensor.shape:
            raise RuntimeError(
                f"size mismatch for {key}: {tuple(tensor.shape)} vs {tuple(t.shape)}"
            )
        t.copy_(tensor)

    vae_keys = {f"audio_vae.{k}" for k in vae_state_dict}
    for key, tensor in iter_safetensors_uncached(sd_path):
        if key not in vae_keys:  # upstream: VAE weights override checkpoint entries
            put(key, tensor)
    for k, v in vae_state_dict.items():
        put(f"audio_vae.{k}", v)


_ST_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def iter_safetensors_uncached(path: str):
    """Yield ``(name, cpu_tensor)`` from a .safetensors file, one tensor at a time, without
    leaving the file in the page cache.

    ``safetensors.safe_open`` memory-maps the whole file, so after a load the 4.6 GB
    checkpoint sits in the guest page cache; under WSL2 that cache is backed by Windows
    commit and, together with the CUDA allocations WSL mirrors, it exhausted the host
    commit twice (docs/setup_audit.md). Here each tensor is read with ``pread`` and its
    byte range is dropped from the cache right away (``POSIX_FADV_DONTNEED``). The bytes
    are the same ones ``safe_open`` would return (little-endian, dense, row-major).
    """
    import json
    import struct

    fd = os.open(path, os.O_RDONLY)
    try:
        (hlen,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        header = json.loads(os.pread(fd, hlen, 8))
        header.pop("__metadata__", None)
        base = 8 + hlen
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = info["data_offsets"]
            buf = bytearray(end - start)
            view, got = memoryview(buf), 0
            while got < len(buf):
                n = os.preadv(fd, [view[got:]], base + start + got)
                if n <= 0:
                    raise OSError(f"short read for {name} in {path}")
                got += n
            os.posix_fadvise(fd, base + start, end - start, os.POSIX_FADV_DONTNEED)
            dtype = _ST_DTYPES[info["dtype"]]
            t = torch.frombuffer(buf, dtype=dtype) if buf else torch.empty(0, dtype=dtype)
            yield name, t.reshape(info["shape"])
    finally:
        os.close(fd)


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
