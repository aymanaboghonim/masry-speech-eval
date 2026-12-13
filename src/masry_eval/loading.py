"""Model download and loading (base VoxCPM2 + Masry-Speech LoRA).

Deliberately loads the LoRA in two explicit steps (build with ``lora_config``, then
``load_lora``) instead of passing ``lora_weights_path`` to ``VoxCPM``: the upstream
constructor only *prints* how many LoRA keys were skipped, so a mismatched adapter would
load silently. Here a skipped key is a hard error.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .config import ModelSpec


class LoRALoadError(RuntimeError):
    pass


@dataclass
class LoadReport:
    base_path: str
    base_revision: str
    lora_path: str | None
    lora_revision: str | None
    lora_config: dict | None
    lora_loaded_keys: int = 0
    lora_skipped_keys: list[str] = field(default_factory=list)
    load_seconds: float = 0.0


def download_base(spec: ModelSpec) -> str:
    return snapshot_download(repo_id=spec.base_repo, revision=spec.base_revision)


def download_lora(spec: ModelSpec) -> tuple[str, str]:
    """Return (local_dir, resolved_commit_sha). Requires HF auth + accepted gate."""
    rev = spec.lora_revision
    is_sha = len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
    sha = rev if is_sha else HfApi().model_info(spec.lora_repo, revision=rev).sha
    path = snapshot_download(
        repo_id=spec.lora_repo, revision=sha, allow_patterns=spec.lora_allow_patterns
    )
    return path, sha


def read_lora_config(lora_dir: str | Path) -> dict:
    with open(Path(lora_dir) / "lora_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    # Model card: LoRAConfig(**cfg.get("lora_config", cfg))
    return cfg.get("lora_config", cfg)


@contextmanager
def low_memory_init(device: str):
    """Construct the model directly on ``device`` in bf16.

    Upstream ``VoxCPM2Model.from_local`` instantiates the 2B model on the CPU in fp32
    (~9 GB) and then loads the 4.6 GB checkpoint on top, peaking around 13-14 GB of host
    RAM. On a 12 GB WSL VM that thrashes swap for tens of minutes. Upstream casts the whole
    model to bf16 right after construction anyway (and the AudioVAE back to fp32 before its
    fp32 weights are loaded), so creating parameters in bf16 from the start gives the same
    weights after ``load_state_dict``. Peak host RAM drops to about the checkpoint size.
    """
    import torch

    if not device.startswith("cuda"):
        yield
        return
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(prev)


def load_model(spec: ModelSpec, with_lora: bool = True):
    """Load VoxCPM2 (bf16) and optionally the Masry-Speech LoRA.

    Returns ``(model, LoadReport)``. When the LoRA is loaded, base-model behaviour can be
    obtained from the same instance with ``model.set_lora_enabled(False)``.
    """
    from voxcpm import VoxCPM

    # VoxCPM2 has its own LoRAConfig (adds ``fusion_concat_proj``); voxcpm.core imports the
    # v1 class. Use the v2 one explicitly. See docs/setup_audit.md.
    from voxcpm.model.voxcpm2 import LoRAConfig

    t0 = time.perf_counter()
    base_path = download_base(spec)
    lora_path = lora_sha = lora_cfg = None
    lora_config = None
    if with_lora:
        lora_path, lora_sha = download_lora(spec)
        lora_cfg = read_lora_config(lora_path)
        lora_config = LoRAConfig(**lora_cfg)

    with low_memory_init(spec.device):
        model = VoxCPM(
            voxcpm_model_path=base_path,
            zipenhancer_model_path=None,
            enable_denoiser=spec.load_denoiser,
            optimize=spec.optimize,
            device=spec.device,
            lora_config=lora_config,
        )
    report = LoadReport(
        base_path=base_path,
        base_revision=spec.base_revision,
        lora_path=lora_path,
        lora_revision=lora_sha,
        lora_config=lora_cfg,
    )
    if with_lora:
        loaded, skipped = model.load_lora(lora_path)
        report.lora_loaded_keys = len(loaded)
        report.lora_skipped_keys = list(skipped)
        if skipped or not loaded:
            raise LoRALoadError(
                f"LoRA mismatch: loaded={len(loaded)} skipped={len(skipped)} "
                f"(first skipped: {list(skipped)[:5]})"
            )
    report.load_seconds = time.perf_counter() - t0
    return model, report
