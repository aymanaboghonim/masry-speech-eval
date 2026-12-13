"""Smoke test: load VoxCPM2 + Masry-Speech LoRA once, synthesize each configured case,
and record VRAM, latency and RTF per case.

Usage:
    uv run python scripts/smoke_test.py --config configs/smoke.yaml

Outputs (under ``<output_dir>/<run_id>/``):
    <case_id>.wav          synthesized audio (gitignored)
    metrics.json           per-case metrics + load report + environment provenance
    config.resolved.yaml   exact config used
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from masry_eval import provenance
from masry_eval.audio import crop_wav, save_wav, wav_stats
from masry_eval.config import Case, GenerationSpec, SmokeConfig, load_config
from masry_eval.loading import load_model
from masry_eval.profiling import cuda_timer, gpu_snapshot, nvidia_smi_used_mib, rtf

log = logging.getLogger("smoke")


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_reference(case: Case, lora_dir: str | None, out_dir: Path) -> str | None:
    if case.reference is None:
        return None
    ref = case.reference
    if ref.startswith("lora:"):
        if lora_dir is None:
            raise ValueError(f"case {case.id}: 'lora:' reference needs the LoRA snapshot")
        ref = str(Path(lora_dir) / ref.removeprefix("lora:"))
    if not Path(ref).exists():
        raise FileNotFoundError(ref)
    if case.reference_max_seconds:
        dst = out_dir / f"{case.id}.reference.wav"
        dur = crop_wav(ref, dst, case.reference_max_seconds)
        log.info("case %s: reference cropped to %.2fs", case.id, dur)
        return str(dst)
    return ref


def synth(model, text: str, gen: GenerationSpec, reference: str | None) -> np.ndarray:
    return model.generate(
        text=gen.text_prefix + text,
        reference_wav_path=reference,
        cfg_value=gen.cfg_value,
        inference_timesteps=gen.inference_timesteps,
        normalize=gen.normalize,
        max_len=gen.max_len,
        retry_badcase=gen.retry_badcase,
    )


def run(cfg: SmokeConfig) -> Path:
    import torch

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; this smoke test measures GPU memory and needs a GPU.")

    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{cfg.run_name}"
    out_dir = cfg.output_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    metrics: dict = {
        "run_id": run_id,
        "environment": provenance.collect(),
        "device_used_mib_before_load": nvidia_smi_used_mib(),
        "cases": [],
    }
    seed_everything(cfg.seed)
    torch.cuda.reset_peak_memory_stats()

    needs_lora = any(c.lora for c in cfg.cases)
    try:
        model, report = load_model(cfg.model, with_lora=needs_lora)
    except Exception as e:  # recorded, then re-raised
        metrics["load_error"] = f"{type(e).__name__}: {e}"
        metrics["gpu_at_failure"] = gpu_snapshot().to_dict()
        _dump(out_dir, metrics)
        raise
    metrics["load"] = report.__dict__ | {"gpu_after_load": gpu_snapshot().to_dict()}
    sr = model.tts_model.sample_rate
    metrics["sample_rate"] = sr
    log.info("loaded in %.1fs, sample_rate=%d", report.load_seconds, sr)

    # Warm-up (untimed): CUDA context, kernels, allocator.
    for _ in range(cfg.warmup_runs):
        synth(model, cfg.warmup_text, cfg.generation, None)

    for case in cfg.cases:
        gen = case.generation or cfg.generation
        rec: dict = {
            "id": case.id,
            "description": case.description,
            "text": case.text,
            "lora": case.lora,
            "generation": gen.model_dump(),
        }
        try:
            if needs_lora:
                model.set_lora_enabled(case.lora)
            ref = resolve_reference(case, report.lora_path, out_dir)
            rec["reference"] = ref
            seed_everything(cfg.seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with cuda_timer() as t:
                wav = synth(model, case.text, gen, ref)
            snap = gpu_snapshot()
            dur = save_wav(out_dir / f"{case.id}.wav", wav, sr)
            rec |= {
                "status": "ok",
                "wav": str(out_dir / f"{case.id}.wav"),
                "wall_seconds": t["seconds"],
                "audio_seconds": dur,
                "rtf": rtf(t["seconds"], dur),
                "gpu": snap.to_dict(),
                "wav_stats": wav_stats(wav),
            }
            log.info(
                "%-14s ok  audio=%.1fs wall=%.1fs rtf=%.3f peak_alloc=%.0fMiB dev_used=%s",
                case.id,
                dur,
                t["seconds"],
                rec["rtf"],
                snap.torch_max_allocated_mib,
                snap.device_used_mib,
            )
        except torch.OutOfMemoryError as e:
            rec |= {
                "status": "oom",
                "error": str(e).splitlines()[0],
                "gpu": gpu_snapshot().to_dict(),
            }
            log.error("%s OOM", case.id)
            torch.cuda.empty_cache()
        except Exception as e:
            rec |= {
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(),
            }
            log.exception("%s failed", case.id)
        metrics["cases"].append(rec)
        _dump(out_dir, metrics)

    if needs_lora:
        model.set_lora_enabled(True)
    _dump(out_dir, metrics)
    return out_dir


def _dump(out_dir: Path, metrics: dict) -> None:
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("--only", nargs="*", help="run only these case ids")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.only:
        cfg = cfg.model_copy(update={"cases": [c for c in cfg.cases if c.id in set(args.only)]})
    out = run(cfg)
    print(f"results: {out}")


if __name__ == "__main__":
    main()
