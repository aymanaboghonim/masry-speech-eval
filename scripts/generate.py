"""Synthesize the test set with VoxCPM2 + Masry-Speech LoRA and/or base VoxCPM2.

Loads the model once (with the LoRA) and runs each requested system; the base system is the
same instance with the LoRA disabled, so both systems share identical base weights.
Resumable: an item whose ``<id>.json`` says ok and whose ``<id>.wav`` exists is skipped.

    uv run python scripts/generate.py --systems masry voxcpm2_base

Outputs: ``results/gen/<system>/<id>.wav`` (gitignored) and ``<id>.json`` per item,
``results/gen/<system>/_run.json`` (config, provenance, load report).
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

from masry_eval import provenance
from masry_eval.audio import wav_stats
from masry_eval.config import GenerationSpec, ModelSpec
from masry_eval.jobs import (
    Job,
    atomic_write_json,
    atomic_write_wav,
    is_done,
    plan_jobs,
    read_jsonl,
)
from masry_eval.loading import load_model
from masry_eval.profiling import cuda_timer, gpu_snapshot, rtf

log = logging.getLogger("generate")
SYSTEMS = {"masry": True, "voxcpm2_base": False}  # name -> LoRA enabled


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def drop_page_cache(dirs) -> None:
    """Ask the kernel to drop cached pages of the (already loaded) checkpoint files.

    Under WSL2 the guest page cache counts against the Windows host's memory commit; the
    4.6 GB checkpoint lingering in cache contributed to a host low-memory event.
    """
    for d in dirs:
        if not d:
            continue
        for p in Path(d).rglob("*"):
            if p.is_file() and p.stat().st_size > 1 << 20:
                fd = os.open(p, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--limit", type=int, default=None, help="first N jobs only (debug)")
    ap.add_argument("--jobs", help="JSONL of Job records to run instead of the test set")
    ap.add_argument("--output-dir", help="override output_dir from the config")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import torch

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    spec = ModelSpec(**cfg["model"])
    gen = GenerationSpec(**cfg["generation"])
    out_root = Path(args.output_dir or cfg["output_dir"])
    manifest = read_jsonl(cfg["manifest"])
    refs = read_jsonl(cfg["refs"])
    jobs = (
        [Job(**d) for d in read_jsonl(args.jobs)]
        if args.jobs
        else plan_jobs(manifest, refs, cfg["seed"], Path(cfg["derived_refs_dir"]))
    )
    if args.limit:
        jobs = jobs[: args.limit]

    todo = {s: [j for j in jobs if not is_done(out_root / s, j.id)] for s in args.systems}
    log.info("pending: %s", {s: len(v) for s, v in todo.items()})
    if not any(todo.values()):
        return

    model, report = load_model(spec, with_lora=True)
    drop_page_cache([report.base_path, report.lora_path])
    sr = model.tts_model.sample_rate
    for _ in range(2):  # untimed warm-up
        model.generate(text=gen.text_prefix + "تجربة سريعة.", cfg_value=gen.cfg_value)

    for system in args.systems:
        out = out_root / system
        model.set_lora_enabled(SYSTEMS[system])
        atomic_write_json(
            out / "_run.json",
            {
                "system": system,
                "lora_enabled": SYSTEMS[system],
                "model": spec.model_dump(),
                "generation": gen.model_dump(),
                "load": report.__dict__,
                "sample_rate": sr,
                "environment": provenance.collect(),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
        )
        for n, job in enumerate(todo[system], 1):
            rec = {"system": system, **job.to_dict(), "generation": gen.model_dump()}
            try:
                seed_everything(job.seed)
                torch.cuda.reset_peak_memory_stats()
                with cuda_timer() as t:
                    wav = model.generate(
                        text=gen.text_prefix + job.text,
                        reference_wav_path=job.ref_path,
                        cfg_value=gen.cfg_value,
                        inference_timesteps=gen.inference_timesteps,
                        normalize=gen.normalize,
                        max_len=gen.max_len,
                        retry_badcase=gen.retry_badcase,
                    )
                snap = gpu_snapshot()
                atomic_write_wav(out / f"{job.id}.wav", wav, sr)
                dur = len(wav) / sr
                rec |= {
                    "status": "ok",
                    "sample_rate": sr,
                    "audio_seconds": dur,
                    "wall_seconds": t["seconds"],
                    "rtf": rtf(t["seconds"], dur),
                    "gpu": snap.to_dict(),
                    "wav_stats": wav_stats(wav),
                }
            except torch.OutOfMemoryError as e:
                rec |= {"status": "oom", "error": str(e).splitlines()[0]}
                torch.cuda.empty_cache()
            except Exception as e:  # recorded; the item is retried on the next run
                rec |= {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
            atomic_write_json(out / f"{job.id}.json", rec)  # written last = commit marker
            log.info(
                "[%s %d/%d] %s %s audio=%.1fs rtf=%s",
                system,
                n,
                len(todo[system]),
                job.id,
                rec["status"],
                rec.get("audio_seconds", 0.0),
                f"{rec['rtf']:.2f}" if "rtf" in rec else "-",
            )
    model.set_lora_enabled(True)


if __name__ == "__main__":
    main()
