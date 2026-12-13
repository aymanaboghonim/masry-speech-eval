"""Typed, validated run configuration loaded from YAML.

Every run is fully described by one YAML file under ``configs/``; the resolved config is
written next to the results so a run can be reproduced from its own output folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    base_repo: str = "openbmb/VoxCPM2"
    base_revision: str = Field(description="Exact commit sha of the base model repo.")
    lora_repo: str = "MLOpsMENA/Masry-Speech"
    lora_revision: str = Field(description="Commit sha (preferred) or branch of the LoRA repo.")
    lora_allow_patterns: list[str] = [
        "lora_weights.safetensors",
        "lora_config.json",
        "config.json",
        "README.md",
        "audio_samples/*",
    ]
    device: str = "cuda"
    optimize: bool = False  # torch.compile; off to match the model card example
    load_denoiser: bool = False


class GenerationSpec(_Strict):
    cfg_value: float = 1.5
    inference_timesteps: int = 10
    normalize: bool = False
    max_len: int = 4096
    retry_badcase: bool = True
    # Model card: prepend "، " as a soft onset buffer for a clean speech start.
    text_prefix: str = ""


class Case(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    description: str = ""
    text: str = Field(min_length=1)
    lora: bool = True
    # Reference audio for zero-shot cloning. ``lora:<path>`` resolves inside the LoRA snapshot.
    reference: str | None = None
    reference_max_seconds: float | None = Field(default=None, gt=0)
    generation: GenerationSpec | None = None  # per-case override


class SmokeConfig(_Strict):
    run_name: str
    seed: int = 1234
    model: ModelSpec
    generation: GenerationSpec = GenerationSpec()
    warmup_text: str
    warmup_runs: int = Field(default=1, ge=1)
    cases: list[Case]
    output_dir: Path = Path("results/smoke")
    sample_rate_hint: Literal[48000] = 48000

    @model_validator(mode="after")
    def _unique_ids(self) -> SmokeConfig:
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate case ids: {ids}")
        return self


def load_config(path: str | Path) -> SmokeConfig:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return SmokeConfig.model_validate(raw)
