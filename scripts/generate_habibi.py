"""External baseline: Habibi-TTS Specialized EGY (F5-TTS architecture), run in .venv-eval.

Mirrors habibi_tts/infer/infer_cli.py (habibi-tts 0.1.3) with its defaults: nfe_step 32,
cfg_strength 2.0, sway -1.0, speed 1.0, Vocos vocoder, 24 kHz output. Same jobs, references
and per-item seeds as the VoxCPM systems (masry_eval.jobs.plan_jobs). F5-TTS needs the
transcript of its reference, so we pass the Habibi transcript of the reference; items whose
reference is cropped (clone conditions ref_2s/3s/4s) have no matching transcript and are
skipped (recorded as status "skipped").

    .venv-eval/bin/python scripts/generate_habibi.py --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from importlib.resources import files
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masry_eval.jobs import (  # noqa: E402
    Job,
    atomic_write_json,
    atomic_write_wav,
    is_done,
    plan_jobs,
    read_jsonl,
)

SYSTEM = "habibi_tts"
REPO = "SWivid/Habibi-TTS"
# Pinned to the revision that was `main` when the results were generated (2026-12-13).
REVISION = "3ad11a152851245c002156526c5e1d0b12f2b9d5"
CKPT = "Specialized/EGY/model_100000.safetensors"
VOCAB = "Specialized/EGY/vocab.txt"
log = logging.getLogger("habibi")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", help="JSONL of Job records to run instead of the test set")
    ap.add_argument("--output-dir", help="override output_dir from the config")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.output_dir or cfg["output_dir"]) / SYSTEM
    jobs = (
        [Job(**d) for d in read_jsonl(args.jobs)]
        if args.jobs
        else plan_jobs(
            read_jsonl(cfg["manifest"]),
            read_jsonl(cfg["refs"]),
            cfg["seed"],
            Path(cfg["derived_refs_dir"]),
        )
    )
    man = {it["id"]: it for it in read_jsonl(cfg["manifest"])}
    if args.limit:
        jobs = jobs[: args.limit]

    def finished(j) -> bool:
        rec = out / f"{j.id}.json"
        return is_done(out, j.id) or (
            rec.exists() and '"status": "skipped"' in rec.read_text(encoding="utf-8")
        )

    todo = [j for j in jobs if not finished(j)]
    log.info("pending: %d", len(todo))
    if not todo:
        return

    from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text
    from habibi_tts.infer import utils_infer as hu
    from huggingface_hub import hf_hub_download
    from hydra.utils import get_class
    from omegaconf import OmegaConf

    model_cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    ckpt = hf_hub_download(REPO, CKPT, revision=REVISION)
    vocab = hf_hub_download(REPO, VOCAB, revision=REVISION)
    vocoder_name = model_cfg.model.mel_spec.mel_spec_type
    dev = "cuda"
    t0 = time.perf_counter()
    model = load_model(
        model_cls,
        model_cfg.model.arch,
        ckpt,
        mel_spec_type=vocoder_name,
        vocab_file=vocab,
        device=dev,
    )
    vocoder = load_vocoder(vocoder_name=vocoder_name, device=dev)
    params = dict(
        nfe_step=hu.nfe_step,
        cfg_strength=hu.cfg_strength,
        sway_sampling_coef=hu.sway_sampling_coef,
        speed=hu.speed,
        target_rms=hu.target_rms,
        cross_fade_duration=hu.cross_fade_duration,
    )
    atomic_write_json(
        out / "_run.json",
        {
            "system": SYSTEM,
            "repo": REPO,
            "revision": REVISION,
            "ckpt": CKPT,
            "vocab": VOCAB,
            "vocoder": vocoder_name,
            "params": params,
            "dialect_id": None,
            "load_seconds": time.perf_counter() - t0,
        },
    )

    for n, job in enumerate(todo, 1):
        rec = {"system": SYSTEM, **job.to_dict(), "generation": params}
        it = man.get(job.id, {})
        if it.get("ref_seconds") is not None:
            rec |= {"status": "skipped", "reason": "cropped reference has no transcript"}
            atomic_write_json(out / f"{job.id}.json", rec)
            continue
        try:
            ref_audio, ref_text = preprocess_ref_audio_text(job.ref_path, job.ref_text)
            torch.manual_seed(job.seed)
            torch.cuda.manual_seed_all(job.seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            wav, sr, _ = hu.infer_process(
                ref_audio,
                ref_text,
                job.text,
                model,
                vocoder,
                mel_spec_type=vocoder_name,
                device=dev,
                dialect_id=None,
                show_info=lambda *a, **k: None,
                **params,
            )
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
            atomic_write_wav(out / f"{job.id}.wav", wav, sr)
            dur = len(wav) / sr
            rec |= {
                "status": "ok",
                "sample_rate": sr,
                "audio_seconds": dur,
                "wall_seconds": wall,
                "rtf": wall / dur if dur else None,
                "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
            }
        except Exception as e:
            rec |= {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
        atomic_write_json(out / f"{job.id}.json", rec)
        log.info(
            "[%s %d/%d] %s %s audio=%.1fs rtf=%s",
            SYSTEM,
            n,
            len(todo),
            job.id,
            rec["status"],
            rec.get("audio_seconds", 0.0),
            f"{rec['rtf']:.2f}" if rec.get("rtf") else "-",
        )


if __name__ == "__main__":
    main()
