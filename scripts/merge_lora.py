"""Fold the Masry-Speech LoRA into VoxCPM2's weights: a standalone bf16 checkpoint (CPU only).

For every LoRA pair (``<layer>.lora_A`` / ``<layer>.lora_B``) the base weight becomes

    W' = bf16( W_fp32 + scaling * B_fp32 @ A_fp32 ),   scaling = alpha / r

where A and B are first rounded to bf16, because at inference the runtime keeps them as bf16
parameters (the model is built in bf16 and ``load_lora`` copies the fp32 file into them).
Everything is streamed tensor by tensor from the base and LoRA safetensors files and written
in the base repo's layout (config.json, tokenizer files, audiovae.pth, model.safetensors with
exactly the base key set, order, dtypes and shapes), so host RAM never holds a whole
checkpoint and no GPU is needed. A per-layer check compares, on random bf16 inputs, the
merged layer with the unmerged LoRA computation (as LoRALinear does it in bf16) and with an
fp32 reference; the worst errors go to ``merge_report.json``. End-to-end parity (generated
audio) is checked separately by ``scripts/quant_smoke.py --quant bf16``.

    uv run python scripts/merge_lora.py --out artifacts/merged/masry-bf16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import snapshot_download

from masry_eval.config import ModelSpec
from masry_eval.lowmem import iter_safetensors_uncached

BASE_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenization_voxcpm2.py",
    "audiovae.pth",
]


FLUSH_BYTES = 512 * 1024**2  # fsync + drop page cache every ~512 MB written
PS = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


def win_free_commit_mb() -> int:
    try:
        out = subprocess.run(
            [
                PS,
                "-NoProfile",
                "-Command",
                "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
        return int(out)
    except Exception:
        return 999999


def host_disk_free_gb(path: str = "/mnt/d") -> float:
    """Free space on the Windows drive holding the WSL disk image (ext4.vhdx lives on D:)."""
    try:
        st = os.statvfs(path)
        return st.f_bavail * st.f_frsize / 1024**3
    except OSError:
        return 1e9


def guard(min_commit_mb: int, min_disk_gb: float) -> None:
    """Pause while Windows free commit is low; abort if the host drive is nearly full."""
    if (d := host_disk_free_gb()) < min_disk_gb:
        raise SystemExit(f"host drive free {d:.1f} GB < {min_disk_gb} GB; aborting merge")
    waited = 0
    while (c := win_free_commit_mb()) < min_commit_mb:
        if waited >= 1800:
            raise SystemExit(f"Windows free commit {c} MB < {min_commit_mb} MB for 30 min")
        print(f"pausing: Windows free commit {c} MB < {min_commit_mb} MB", flush=True)
        time.sleep(30)
        waited += 30


def read_header(path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def layer_check(w, a, b, s: float, merged) -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, w.shape[1], generator=g).to(torch.bfloat16)
    y_lora = F.linear(x, w) + F.linear(F.linear(x, a), b) * s  # LoRALinear.forward in bf16
    y_merged = F.linear(x, merged)
    y_ref = F.linear(x.float(), w.float() + s * (b.float() @ a.float()))
    return {
        "max_abs_merged_vs_lora": float((y_merged.float() - y_lora.float()).abs().max()),
        "max_abs_lora_vs_fp32": float((y_lora.float() - y_ref).abs().max()),
        "max_abs_merged_vs_fp32": float((y_merged.float() - y_ref).abs().max()),
        "max_abs_output": float(y_ref.abs().max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--out", default="artifacts/merged/masry-bf16")
    ap.add_argument("--min-commit-mb", type=int, default=4000)
    ap.add_argument("--min-disk-gb", type=float, default=15.0)
    args = ap.parse_args()
    guard(args.min_commit_mb, args.min_disk_gb)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    spec = ModelSpec(**yaml.safe_load(Path(args.config).read_text("utf-8"))["model"])
    base = Path(snapshot_download(spec.base_repo, revision=spec.base_revision))
    lora = Path(
        snapshot_download(
            spec.lora_repo, revision=spec.lora_revision, allow_patterns=spec.lora_allow_patterns
        )
    )
    lcfg = json.loads((lora / "lora_config.json").read_text("utf-8"))
    lcfg = lcfg.get("lora_config", lcfg)
    scaling = lcfg["alpha"] / lcfg["r"]

    lw = dict(iter_safetensors_uncached(str(lora / "lora_weights.safetensors")))
    pairs = {k[: -len(".lora_A")] for k in lw if k.endswith(".lora_A")}
    header = read_header(base / "model.safetensors")
    keys = sorted(header, key=lambda k: header[k]["data_offsets"][0])
    missing = [p for p in pairs if f"{p}.weight" not in header]
    if missing or not pairs:
        raise SystemExit(f"LoRA layers without a base weight: {missing[:5]} (pairs={len(pairs)})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, off = {}, 0
    for k in keys:
        n = off + (header[k]["data_offsets"][1] - header[k]["data_offsets"][0])
        meta[k] = {
            "dtype": header[k]["dtype"],
            "shape": header[k]["shape"],
            "data_offsets": [off, n],
        }
        off = n
    meta["__metadata__"] = {"format": "pt"}
    hb = json.dumps(meta, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)

    sha = hashlib.sha256()
    checks, merged_n, since_flush = [], 0, 0
    tmp = out / "model.safetensors.tmp"
    with open(tmp, "wb") as f:
        for chunk in (struct.pack("<Q", len(hb)), hb):
            f.write(chunk)
            sha.update(chunk)
        for k, t in iter_safetensors_uncached(str(base / "model.safetensors")):
            layer = k[: -len(".weight")] if k.endswith(".weight") else None
            if layer in pairs:
                if t.dtype != torch.bfloat16:
                    raise SystemExit(f"{k}: expected bf16, got {t.dtype}")
                a = lw[f"{layer}.lora_A"].to(torch.bfloat16)
                b = lw[f"{layer}.lora_B"].to(torch.bfloat16)
                new = (t.float() + scaling * (b.float() @ a.float())).to(torch.bfloat16)
                checks.append(
                    {
                        "layer": layer,
                        "delta_rel_norm": float(
                            (new.float() - t.float()).norm() / t.float().norm()
                        ),
                        **layer_check(t, a, b, scaling, new),
                    }
                )
                t = new
                merged_n += 1
            data = t.contiguous().view(torch.uint8).numpy().tobytes()
            if len(data) != meta[k]["data_offsets"][1] - meta[k]["data_offsets"][0]:
                raise SystemExit(f"{k}: size mismatch")
            f.write(data)
            sha.update(data)
            since_flush += len(data)
            if since_flush >= FLUSH_BYTES:
                f.flush()
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                since_flush = 0
                guard(args.min_commit_mb, args.min_disk_gb)
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if merged_n != len(pairs):
        raise SystemExit(f"merged {merged_n} of {len(pairs)} LoRA layers")
    print(f"merged {merged_n} LoRA layers == {len(pairs)} pairs", flush=True)
    os.replace(tmp, out / "model.safetensors")

    for fn in BASE_FILES:
        src, dst = (base / fn).resolve(), out / fn
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    worst = {k: max(c[k] for c in checks) for k in checks[0] if k.startswith("max_abs")}
    rep = {
        "base_repo": spec.base_repo,
        "base_revision": spec.base_revision,
        "lora_repo": spec.lora_repo,
        "lora_revision": spec.lora_revision,
        "lora_config": lcfg,
        "scaling": scaling,
        "merged_layers": merged_n,
        "model_safetensors_bytes": (out / "model.safetensors").stat().st_size,
        "model_safetensors_sha256": sha.hexdigest(),
        "layer_check_worst": worst,
        "layer_check_note": "random bf16 inputs (8 x in_features); errors in output units",
    }
    (out / "merge_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out.parent / "merge_layers.json").write_text(json.dumps(checks, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "lora_config"}, indent=1))


if __name__ == "__main__":
    main()
