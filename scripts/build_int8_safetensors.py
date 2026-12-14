"""Build a safetensors int8 checkpoint of the merged Masry-Speech model and check it.

Step `build` (GPU): load the merged bf16 checkpoint (low-memory loader), quantize every
nn.Linear outside the AudioVAE with torchao Int8WeightOnlyConfig (the same layers as the
evaluated int8 variant), generate N smoke sentences, then save the weights with torchao's
safetensors flattening (no pickle) as `model.int8.safetensors` next to copies of config,
tokenizer and audiovae files.

Step `check` (GPU, fresh process): load that directory with `release/int8/load_int8.py`
(only voxcpm + torchao + safetensors), generate the same sentences with the same seeds and
compare the audio with the `build` output (expected: identical samples).

    uv run python scripts/build_int8_safetensors.py build --out artifacts/stage/Masry-Speech-merged-int8
    uv run python scripts/build_int8_safetensors.py check --out artifacts/stage/Masry-Speech-merged-int8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

MERGED = ROOT / "artifacts/merged/masry-bf16"
COPY = [
    "config.json",
    "audiovae.pth",
    "special_tokens_map.json",
    "tokenization_voxcpm2.py",
    "tokenizer.json",
    "tokenizer_config.json",
]
MIB = 1024**2


def keep(m: nn.Module, fqn: str) -> bool:
    return isinstance(m, nn.Linear) and not fqn.startswith("audio_vae") and m.out_features % 8 == 0


def read_jobs(n: int) -> list[dict]:
    lines = (ROOT / "data/testset/v2/jobs.jsonl").read_text("utf-8").splitlines()
    return [json.loads(x) for x in lines[:n]]


def generate(model, jobs, out: Path, tag: str) -> list[dict]:
    from generate import seed_everything

    gen = yaml.safe_load((ROOT / "configs/eval.yaml").read_text("utf-8"))["generation"]
    sr = model.tts_model.sample_rate
    model.generate(text=gen["text_prefix"] + "تجربة سريعة.", cfg_value=gen["cfg_value"])
    torch.cuda.reset_peak_memory_stats()
    recs = []
    for j in jobs:
        seed_everything(j["seed"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav = model.generate(
            text=gen["text_prefix"] + j["text"],
            reference_wav_path=str(ROOT / j["ref_path"]),
            cfg_value=gen["cfg_value"],
            inference_timesteps=gen["inference_timesteps"],
            normalize=gen["normalize"],
            max_len=gen["max_len"],
            retry_badcase=gen["retry_badcase"],
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out.mkdir(parents=True, exist_ok=True)
        sf.write(out / f"{tag}_{j['id']}.wav", wav, sr)
        recs.append(
            {"id": j["id"], "seconds": dt, "audio_s": len(wav) / sr, "rtf": dt / (len(wav) / sr)}
        )
    peak = torch.cuda.max_memory_allocated() / MIB
    for r in recs:
        r["peak_alloc_mib"] = peak
    return recs


def build(out: Path, n: int, work: Path) -> None:
    from safetensors.torch import save_file
    from torchao.prototype.safetensors.safetensors_support import flatten_tensor_state_dict
    from torchao.quantization import Int8WeightOnlyConfig, quantize_

    from masry_eval.loading import load_local

    model, _ = load_local(str(MERGED))
    tts = model.tts_model
    nq = sum(1 for name, m in tts.named_modules() if keep(m, name))
    quantize_(tts, Int8WeightOnlyConfig(), filter_fn=keep)
    torch.cuda.empty_cache()
    weights_mib = torch.cuda.memory_allocated() / MIB
    recs = generate(model, read_jobs(n), work, "build")

    sd = {k: v for k, v in tts.state_dict().items() if not k.startswith("audio_vae.")}
    tensors, metadata = flatten_tensor_state_dict(sd)
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "model.int8.safetensors"), metadata=metadata)
    for f in COPY:
        shutil.copy2(MERGED / f, out / f)
    shutil.copy2(ROOT / "release/int8/load_int8.py", out / "load_int8.py")
    report = {
        "quantized_linears": nq,
        "weights_mib_after_quant": weights_mib,
        "file_bytes": (out / "model.int8.safetensors").stat().st_size,
        "items": recs,
    }
    (work / "build.json").write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=1))
    print(
        "mean RTF", np.mean([r["rtf"] for r in recs]), "peak alloc MiB", recs[0]["peak_alloc_mib"]
    )


def check(out: Path, n: int, work: Path) -> None:
    spec = importlib.util.spec_from_file_location("load_int8", out / "load_int8.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t0 = time.perf_counter()
    model = mod.load_int8(str(out))
    load_s = time.perf_counter() - t0
    weights_mib = torch.cuda.memory_allocated() / MIB
    recs = generate(model, read_jobs(n), work, "check")
    same = []
    for r in recs:
        a, _ = sf.read(work / f"build_{r['id']}.wav", dtype="float32")
        b, _ = sf.read(work / f"check_{r['id']}.wav", dtype="float32")
        ok = a.shape == b.shape and np.array_equal(a, b)
        diff = float(np.max(np.abs(a - b))) if a.shape == b.shape else None
        same.append({"id": r["id"], "identical": ok, "max_abs_diff": diff})
    report = {"load_seconds": load_s, "weights_mib": weights_mib, "items": recs, "compare": same}
    (work / "check.json").write_text(json.dumps(report, indent=1), "utf-8")
    print(json.dumps(same, indent=1))
    print(
        "load_s",
        round(load_s, 1),
        "weights MiB",
        round(weights_mib),
        "mean RTF",
        np.mean([r["rtf"] for r in recs]),
        "peak alloc MiB",
        recs[0]["peak_alloc_mib"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "check"])
    ap.add_argument("--out", default="artifacts/stage/Masry-Speech-merged-int8")
    ap.add_argument("--work", default="artifacts/smoke/int8_safetensors")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    out, work = ROOT / a.out, ROOT / a.work
    work.mkdir(parents=True, exist_ok=True)
    (build if a.step == "build" else check)(out, a.n, work)


if __name__ == "__main__":
    main()
