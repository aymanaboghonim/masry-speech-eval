"""Smoke-test client for a running vLLM-Omni VoxCPM2 server (see scripts/vllm_omni_smoke.sh).

Sends the first N test-set-v2 items to /v1/audio/speech with the item's reference audio
(voice cloning, same text prefix as the main evaluation), saves the wavs + per-item records
in the layout scripts/score.py reads (artifacts/smoke/masry_vllm_omni/), and measures one
streaming time-to-first-audio. Peak VRAM is sampled by the caller with nvidia-smi.
Runs with the vLLM-Omni venv's python (needs only requests + soundfile/numpy).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import requests
import soundfile as sf


def read_jsonl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--jobs", default="data/testset/v2/jobs.jsonl")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--prefix", default="، ")
    ap.add_argument("--out", default="artifacts/smoke/masry_vllm_omni")
    ap.add_argument("--system", default="masry_vllm_omni")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = requests.get(f"{args.base}/v1/models", timeout=30).json()["data"][0]["id"]
    jobs = read_jsonl(args.jobs)
    jobs = jobs[: args.n] if args.n > 0 else jobs  # --n 0: all jobs

    def payload(j, stream=False):
        ref = base64.b64encode(Path(j["ref_path"]).read_bytes()).decode()
        p = {
            "model": model,
            "input": args.prefix + j["text"],
            "voice": "default",
            "response_format": "pcm" if stream else "wav",
            "ref_audio": f"data:audio/wav;base64,{ref}",
        }
        if stream:
            p |= {"stream": True, "stream_format": "audio"}
        return p

    recs = []
    for j in jobs:
        done = out / f"{j['id']}.json"
        if done.exists() and json.loads(done.read_text("utf-8")).get("status") == "ok":
            recs.append(json.loads(done.read_text("utf-8")))  # resume
            continue
        rec = {"system": args.system, **j}
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{args.base}/v1/audio/speech", json=payload(j), timeout=600)
            wall = time.perf_counter() - t0
            r.raise_for_status()
            wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
            sf.write(out / f"{j['id']}.wav", wav, sr)
            dur = len(wav) / sr
            rec |= {
                "status": "ok",
                "sample_rate": sr,
                "audio_seconds": dur,
                "wall_seconds": wall,
                "rtf": wall / dur if dur else None,
                "peak_abs": float(abs(wav).max()) if len(wav) else 0.0,
            }
        except Exception as e:
            rec |= {
                "status": "error",
                "error": repr(e)[:2000],
                "body": getattr(locals().get("r"), "text", "")[:2000],
            }
        (out / f"{j['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), "utf-8")
        recs.append(rec)
        print(j["id"], rec["status"], rec.get("rtf"), rec.get("error", ""), flush=True)

    stream = {}
    try:
        t0 = time.perf_counter()
        with requests.post(
            f"{args.base}/v1/audio/speech", json=payload(jobs[0], True), stream=True, timeout=600
        ) as r:
            r.raise_for_status()
            nbytes = 0
            for chunk in r.iter_content(chunk_size=None):
                if chunk and "ttfa_seconds" not in stream:
                    stream["ttfa_seconds"] = time.perf_counter() - t0
                nbytes += len(chunk)
        stream |= {
            "id": jobs[0]["id"],
            "total_seconds": time.perf_counter() - t0,
            "pcm_bytes": nbytes,
        }
    except Exception as e:
        stream = {"error": repr(e)[:2000]}

    ok = [r for r in recs if r["status"] == "ok"]
    run = {
        "system": args.system,
        "model": model,
        "items": len(recs),
        "ok": len(ok),
        "mean_rtf": sum(r["rtf"] for r in ok) / len(ok) if ok else None,
        "streaming": stream,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "_run.json").write_text(json.dumps(run, indent=1), "utf-8")
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
