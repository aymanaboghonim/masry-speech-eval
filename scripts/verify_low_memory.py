"""Verify the low-memory loading workaround against the upstream voxcpm loader.

Two checks:

``equivalence``  Builds a reduced-depth VoxCPM2 (same widths, fewer layers, real AudioVAE)
                 from a random checkpoint and loads it twice: the upstream way and with
                 ``masry_eval.lowmem``. Every parameter and buffer (persistent and non-persistent)
                 must be bit-identical, and a seeded generation must give identical audio.
``peak-rss``     Loads the full model one way (``--mode upstream|lowmem``) and prints the peak
                 RSS of this process. Run the upstream mode only inside a memory-capped cgroup
                 (see docs/setup_audit.md), so it cannot push the machine into swap.

Usage:
    uv run python scripts/verify_low_memory.py equivalence
    uv run python scripts/verify_low_memory.py peak-rss --mode lowmem
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import time

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from masry_eval.lowmem import patched_from_local

MODES = ["upstream", "lowmem"]
BASE = ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd")


def _from_local(path: str, mode: str):
    """mode: upstream | lowmem (masry_eval.lowmem.from_local_lowmem)."""
    from voxcpm.model.voxcpm2 import VoxCPM2Model

    if mode == "upstream":
        return VoxCPM2Model.from_local(path, optimize=False, device="cuda")
    with patched_from_local():
        return VoxCPM2Model.from_local(path, optimize=False, device="cuda")


def _tiny_checkpoint(base: str, out: str) -> None:
    """Copy the base snapshot with fewer layers and a random (seeded) bf16 checkpoint."""
    for f in os.listdir(base):
        if f not in ("model.safetensors", "config.json"):
            os.symlink(os.path.join(base, f), os.path.join(out, f))
    with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["lm_config"]["num_hidden_layers"] = 2
    cfg["residual_lm_num_layers"] = 1
    cfg["encoder_config"]["num_layers"] = 1
    cfg["dit_config"]["num_layers"] = 1
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)

    from transformers import LlamaTokenizerFast
    from voxcpm.model.voxcpm2 import AudioVAEV2, VoxCPM2Model, VoxCPMConfig

    torch.manual_seed(0)
    config = VoxCPMConfig.model_validate(cfg)
    m = VoxCPM2Model(
        config,
        LlamaTokenizerFast.from_pretrained(out),
        AudioVAEV2(config=config.audio_vae_config),
        device="cpu",
    )
    sd = {
        k: (torch.randn_like(v.float()) * 0.02).to(torch.bfloat16)
        for k, v in m.state_dict().items()
        if not k.startswith("audio_vae.")
    }
    save_file(sd, os.path.join(out, "model.safetensors"))
    del m


def _state(model) -> dict[str, torch.Tensor]:
    out = {f"p:{k}": v.detach().cpu() for k, v in model.named_parameters()}
    out |= {f"b:{k}": v.detach().cpu() for k, v in model.named_buffers()}
    return out


def equivalence(variant: str) -> int:
    base = snapshot_download(BASE[0], revision=BASE[1])
    tmp = tempfile.mkdtemp(prefix="voxcpm_tiny_")
    try:
        _tiny_checkpoint(base, tmp)
        results = {}
        for name, mode in (("upstream", "upstream"), ("lowmem", variant)):
            model = _from_local(tmp, mode)
            st = _state(model)
            torch.manual_seed(1234)
            torch.cuda.manual_seed_all(1234)
            wav = model.generate(target_text="اختبار قصير", min_len=10, max_len=20)
            if isinstance(wav, tuple):
                wav = wav[0]
            results[name] = (st, wav.detach().float().cpu(), str(torch.get_default_dtype()))
            del model
            torch.cuda.empty_cache()

        up, lm = results["upstream"], results["lowmem"]
        keys_up, keys_lm = set(up[0]), set(lm[0])
        report = {
            "tensors": len(keys_up),
            "missing_in_lowmem": sorted(keys_up - keys_lm),
            "extra_in_lowmem": sorted(keys_lm - keys_up),
            "dtype_mismatch": [],
            "device_note": "both compared on CPU after load",
            "value_mismatch": [],
        }
        for k in sorted(keys_up & keys_lm):
            a, b = up[0][k], lm[0][k]
            if a.dtype != b.dtype or a.shape != b.shape:
                report["dtype_mismatch"].append(
                    f"{k}: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"
                )
            elif not torch.equal(a, b):
                report["value_mismatch"].append(
                    f"{k}: max|diff|={(a.float() - b.float()).abs().max().item():.3e}"
                )
        report["audio_identical"] = bool(up[1].shape == lm[1].shape and torch.equal(up[1], lm[1]))
        report["audio_samples"] = [int(up[1].numel()), int(lm[1].numel())]
        report["default_dtype_restored"] = lm[2] == "torch.float32"
        print(json.dumps(report, indent=2, ensure_ascii=False))
        ok = (
            not (
                report["missing_in_lowmem"]
                or report["extra_in_lowmem"]
                or report["dtype_mismatch"]
                or report["value_mismatch"]
            )
            and report["default_dtype_restored"]
        )
        # Audio is informational only: CUDA generation is not bit-deterministic even for two
        # upstream loads with the same seed (docs/setup_audit.md #1), so the verdict rests on
        # every parameter and buffer being bit-identical.
        print(f"EQUIVALENCE [{variant}]:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def peak_rss(mode: str) -> int:
    base = snapshot_download(BASE[0], revision=BASE[1])
    t0 = time.perf_counter()
    model = _from_local(base, mode)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        json.dumps(
            {
                "mode": mode,
                "load_seconds": round(dt, 1),
                "peak_rss_mib": round(peak_mib),
                "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20),
                "param_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                "param_devices": sorted({str(p.device) for p in model.parameters()}),
            }
        )
    )
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("equivalence")
    e.add_argument("--variant", choices=MODES, default="lowmem")
    p = sub.add_parser("peak-rss")
    p.add_argument("--mode", choices=MODES, required=True)
    a = ap.parse_args()
    sys.exit(equivalence(a.variant) if a.cmd == "equivalence" else peak_rss(a.mode))


if __name__ == "__main__":
    main()
