"""Latency benchmark for Masry-Speech (VoxCPM2 + LoRA) on the local GPU.

For three fixed texts (short / medium / long, from the blind set) and one fixed reference:
warm-up runs, then N timed non-streaming runs (wall time, audio seconds, RTF, peak VRAM)
and N streaming runs (time-to-first-audio = time until the first chunk is yielded).

    uv run python scripts/benchmark_latency.py --runs 10            # optimize=False (card)
    uv run python scripts/benchmark_latency.py --runs 10 --optimize # torch.compile attempt

Output: results/latency/<tag>.json (per-run records + summary).
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
import traceback
from pathlib import Path

import yaml

from masry_eval import provenance
from masry_eval.config import GenerationSpec, ModelSpec
from masry_eval.jobs import atomic_write_json, read_jsonl
from masry_eval.loading import load_model
from masry_eval.profiling import gpu_snapshot

TEXT_IDS = {"short": "cs_16", "medium": "cs_02", "long": "rob_01"}
REF_ID = "ref_hab0055"


def summarize(xs):
    xs = sorted(xs)
    return {
        "n": len(xs),
        "mean": statistics.fmean(xs),
        "median": statistics.median(xs),
        "p90": xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))],
        "min": xs[0],
        "max": xs[-1],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--system", choices=["masry", "voxcpm2_base"], default="masry")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import torch

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    spec = ModelSpec(**{**cfg["model"], "optimize": args.optimize})
    gen = GenerationSpec(**cfg["generation"])
    texts = {it["id"]: it["text"] for it in read_jsonl(cfg["manifest"])}
    ref = {r["id"]: r for r in read_jsonl(cfg["refs"])}[REF_ID]["path"]
    tag = f"{args.system}{'_optimize' if args.optimize else ''}"
    out = Path("results/latency") / f"{tag}.json"

    report: dict = {"tag": tag, "environment": provenance.collect(), "runs": []}
    t0 = time.perf_counter()
    try:
        model, load = load_model(spec, with_lora=True)
    except Exception as e:
        report["load_error"] = repr(e)
        report["traceback"] = traceback.format_exc()
        atomic_write_json(out, report)
        raise
    model.set_lora_enabled(args.system == "masry")
    report["load_seconds"] = time.perf_counter() - t0
    sr = model.tts_model.sample_rate
    kw = dict(
        reference_wav_path=ref,
        cfg_value=gen.cfg_value,
        inference_timesteps=gen.inference_timesteps,
        normalize=gen.normalize,
        max_len=gen.max_len,
        retry_badcase=False,  # retries would make timing depend on the retry heuristic
    )

    def run_once(text, streaming):
        torch.manual_seed(0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        ttfa = None
        if streaming:
            chunks = []
            for ch in model.generate_streaming(text=gen.text_prefix + text, **kw):
                if ttfa is None:
                    torch.cuda.synchronize()
                    ttfa = time.perf_counter() - t
                chunks.append(len(ch))
            n = sum(chunks)
        else:
            n = len(model.generate(text=gen.text_prefix + text, **kw))
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
        return {
            "wall_seconds": wall,
            "audio_seconds": n / sr,
            "rtf": wall / (n / sr) if n else float("nan"),
            "ttfa_seconds": ttfa,
            "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
            "device_used_mib": gpu_snapshot().device_used_mib,
        }

    tw = time.perf_counter()
    for _ in range(args.warmup):
        run_once(texts[TEXT_IDS["medium"]], False)
    report["warmup_seconds"] = time.perf_counter() - tw

    for length, tid in TEXT_IDS.items():
        for streaming in (False, True):
            for i in range(args.runs):
                r = run_once(texts[tid], streaming)
                report["runs"].append(
                    {"length": length, "text_id": tid, "streaming": streaming, "i": i, **r}
                )
                logging.info("%s %s stream=%s %d: %s", tag, length, streaming, i, r)
            atomic_write_json(out, report)

    summ = {}
    for length in TEXT_IDS:
        rs = [r for r in report["runs"] if r["length"] == length]
        ns = [r for r in rs if not r["streaming"]]
        st = [r for r in rs if r["streaming"]]
        summ[length] = {
            "audio_seconds": summarize([r["audio_seconds"] for r in ns]),
            "rtf": summarize([r["rtf"] for r in ns]),
            "rtf_streaming": summarize([r["rtf"] for r in st]),
            "ttfa_seconds": summarize([r["ttfa_seconds"] for r in st]),
            "peak_alloc_mib": max(r["peak_alloc_mib"] for r in rs),
            "device_used_mib_max": max(r["device_used_mib"] or 0 for r in rs),
        }
    report["summary"] = summ
    atomic_write_json(out, report)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
