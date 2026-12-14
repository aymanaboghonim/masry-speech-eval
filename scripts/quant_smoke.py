"""Smoke test: the merged Masry checkpoint in bf16 / int8 / int4 weight-only quantization.

Loads ``artifacts/merged/masry-bf16`` (scripts/merge_lora.py), optionally quantizes every
``nn.Linear`` outside the AudioVAE (the VAE stays fp32, as upstream keeps it), then runs a
few test-set-v2 items with the same seeds, references and generation settings as the main
evaluation. Records load time, weight memory, peak VRAM, peak host RAM, RTF per item and one
streaming time-to-first-audio. Audio and per-item records go to
``artifacts/smoke/masry_merged_<quant>/`` in the layout scripts/score.py reads, so CER can be
scored with the same ASR models (GEN_DIR=artifacts/smoke).

    uv run python scripts/quant_smoke.py --quant int8 [--backend torchao|bnb] [--n 3]
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import seed_everything  # noqa: E402
from masry_eval import provenance  # noqa: E402
from masry_eval.audio import wav_stats  # noqa: E402
from masry_eval.config import GenerationSpec  # noqa: E402
from masry_eval.jobs import atomic_write_json, atomic_write_wav, is_done, read_jsonl  # noqa: E402
from masry_eval.loading import load_local  # noqa: E402
from masry_eval.profiling import cuda_timer, gpu_snapshot, rtf  # noqa: E402

log = logging.getLogger("quant_smoke")
MIB = 1024**2


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def quant_filter(group: int):
    def f(m: nn.Module, fqn: str) -> bool:
        return (
            isinstance(m, nn.Linear)
            and not fqn.startswith("audio_vae")
            and m.in_features % group == 0
            and m.out_features % 8 == 0
        )

    return f


def quantize_torchao(tts: nn.Module, quant: str) -> dict:
    from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

    group = 128
    # "plain" int4 needs the external mslk kernels; tile_packed_to_4d uses torch's own
    # tinygemm int4 kernel (aten._weight_int4pack_mm), available in stock CUDA builds.
    cfg = (
        Int8WeightOnlyConfig()
        if quant == "int8"
        else Int4WeightOnlyConfig(group_size=group, int4_packing_format="tile_packed_to_4d")
    )
    keep = quant_filter(group if quant == "int4" else 1)
    n = sum(1 for name, m in tts.named_modules() if keep(m, name))
    quantize_(tts, cfg, filter_fn=keep)
    return {"backend": "torchao", "config": repr(cfg), "quantized_linears": n}


def quantize_bnb(tts: nn.Module, quant: str) -> dict:
    import bitsandbytes as bnb

    keep = quant_filter(64 if quant == "int4" else 1)
    targets = [(name, m) for name, m in tts.named_modules() if keep(m, name)]
    for name, m in targets:
        parent = tts.get_submodule(name.rsplit(".", 1)[0]) if "." in name else tts
        dev = m.weight.device
        if quant == "int8":
            q = bnb.nn.Linear8bitLt(
                m.in_features,
                m.out_features,
                bias=m.bias is not None,
                has_fp16_weights=False,
                threshold=6.0,
            )
            q.weight = bnb.nn.Int8Params(
                m.weight.data.cpu(), requires_grad=False, has_fp16_weights=False
            )
        else:
            q = bnb.nn.Linear4bit(
                m.in_features,
                m.out_features,
                bias=m.bias is not None,
                compute_dtype=torch.bfloat16,
                quant_type="nf4",
            )
            q.weight = bnb.nn.Params4bit(m.weight.data.cpu(), requires_grad=False, quant_type="nf4")
        if m.bias is not None:
            q.bias = nn.Parameter(m.bias.data, requires_grad=False)
        setattr(parent, name.rsplit(".", 1)[-1], q.to(dev))
        del m
        torch.cuda.empty_cache()
    return {
        "backend": "bitsandbytes",
        "quant_type": "nf4" if quant == "int4" else "LLM.int8",
        "quantized_linears": len(targets),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", choices=["bf16", "int8", "int4"], required=True)
    ap.add_argument("--backend", choices=["torchao", "bnb"], default="torchao")
    ap.add_argument("--model-dir", default="artifacts/merged/masry-bf16")
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--jobs", default="data/testset/v2/jobs.jsonl")
    ap.add_argument("--n", type=int, default=3, help="first N jobs; 0 = all")
    ap.add_argument("--save", help="torch.save the (quantized) state dict here, for its size")
    ap.add_argument("--out-root", default="artifacts/smoke")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    gen = GenerationSpec(**yaml.safe_load(Path(args.config).read_text("utf-8"))["generation"])
    jobs = read_jsonl(args.jobs)
    jobs = jobs[: args.n] if args.n else jobs
    name = f"masry_merged_{args.quant}" + ("" if args.backend == "torchao" else "_bnb")
    out = Path(args.out_root) / name
    run: dict = {
        "system": name,
        "quant": args.quant,
        "model_dir": args.model_dir,
        "generation": gen.model_dump(),
        "environment": provenance.collect(),
    }

    if all(is_done(out, j["id"]) for j in jobs) and (out / "_run.json").exists():
        print(f"{name}: all {len(jobs)} items done")
        return

    model, load_s = load_local(args.model_dir)
    tts = model.tts_model
    run["load_seconds"] = load_s
    run["bf16_weights_mib"] = torch.cuda.memory_allocated() / MIB
    if args.quant != "bf16":
        t0 = time.perf_counter()
        fn = quantize_torchao if args.backend == "torchao" else quantize_bnb
        run["quantization"] = fn(tts, args.quant)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        run["quantize_seconds"] = time.perf_counter() - t0
    run["weights_mib_after_quant"] = torch.cuda.memory_allocated() / MIB
    run["after_load"] = gpu_snapshot().to_dict()
    if args.save:
        try:
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            torch.save(tts.state_dict(), args.save)
            run["saved_state_dict_bytes"] = Path(args.save).stat().st_size
        except Exception as e:
            run["saved_state_dict_error"] = repr(e)

    sr = tts.sample_rate
    for _ in range(2):
        model.generate(text=gen.text_prefix + "تجربة سريعة.", cfg_value=gen.cfg_value)
    torch.cuda.reset_peak_memory_stats()
    kw = dict(
        cfg_value=gen.cfg_value,
        inference_timesteps=gen.inference_timesteps,
        normalize=gen.normalize,
        max_len=gen.max_len,
        retry_badcase=gen.retry_badcase,
    )
    items = []
    for j in jobs:
        if is_done(out, j["id"]):
            continue
        rec = {"system": name, **j, "generation": gen.model_dump()}
        try:
            seed_everything(j["seed"])
            with cuda_timer() as t:
                wav = model.generate(
                    text=gen.text_prefix + j["text"], reference_wav_path=j["ref_path"], **kw
                )
            atomic_write_wav(out / f"{j['id']}.wav", wav, sr)
            dur = len(wav) / sr
            rec |= {
                "status": "ok",
                "sample_rate": sr,
                "audio_seconds": dur,
                "wall_seconds": t["seconds"],
                "rtf": rtf(t["seconds"], dur),
                "wav_stats": wav_stats(wav),
            }
        except Exception as e:
            rec |= {"status": "error", "error": repr(e), "traceback": traceback.format_exc()}
        atomic_write_json(out / f"{j['id']}.json", rec)
        items.append(rec)
        log.info("%s %s %s rtf=%s", name, j["id"], rec["status"], rec.get("rtf"))

    # one streaming run (first item) for time-to-first-audio
    j = jobs[0]
    seed_everything(j["seed"])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ttfa = None
    n_chunks = 0
    try:
        for _ in model.generate_streaming(
            text=gen.text_prefix + j["text"], reference_wav_path=j["ref_path"], **kw
        ):
            if ttfa is None:
                torch.cuda.synchronize()
                ttfa = time.perf_counter() - t0
            n_chunks += 1
        run["streaming"] = {
            "id": j["id"],
            "ttfa_seconds": ttfa,
            "chunks": n_chunks,
            "total_seconds": time.perf_counter() - t0,
        }
    except Exception as e:
        run["streaming"] = {"error": repr(e)}

    # resumable: summarize every item on disk, not just this invocation's
    items = [
        json.loads((out / f"{j['id']}.json").read_text("utf-8"))
        for j in jobs
        if (out / f"{j['id']}.json").exists()
    ]
    ok = [r for r in items if r["status"] == "ok"]
    run |= {
        "items": len(items),
        "ok": len(ok),
        "mean_rtf": sum(r["rtf"] for r in ok) / len(ok) if ok else None,
        "peak": gpu_snapshot().to_dict(),
        "peak_host_rss_mib": peak_rss_mib(),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_write_json(out / "_run.json", run)
    print(
        json.dumps(
            {k: v for k, v in run.items() if k not in ("environment", "generation")},
            indent=1,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
