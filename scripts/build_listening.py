"""Select the listening-test items and write loudness-matched audio (CPU only).

    uv run python scripts/build_listening.py [--config configs/listening.yaml]

Writes listening_test/plan.json (the selection; committed) and
results/listening/audio/<system>__<item>.wav (loudness-matched copies; gitignored).
The page served to raters never sees system names: listening_test/server.py maps opaque
per-session tokens to these files. See docs/listening_test.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from masry_eval.jobs import read_jsonl  # noqa: E402

SYSTEMS = ("masry", "voxcpm2_base", "habibi_tts")


def gen_record(gen_dir: Path, system: str, item: str) -> dict | None:
    p = gen_dir / system / f"{item}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    return (
        rec if rec.get("status") == "ok" and (gen_dir / system / f"{item}.wav").exists() else None
    )


def usable(gen_dir: Path, item: str, max_s: float) -> bool:
    for s in SYSTEMS:
        r = gen_record(gen_dir, s, item)
        if r is None or (r.get("audio_seconds") or 1e9) > max_s:
            return False
    return True


def loudness_match(src: Path, dst: Path, target_dbfs: float) -> float:
    """RMS-match to target dBFS (mono), limit peaks to -1 dBFS, keep native sample rate."""
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
    gain = 10 ** (target_dbfs / 20) / rms if rms > 1e-6 else 1.0
    y = x * gain
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    lim = 10 ** (-1 / 20)
    if peak > lim:
        y *= lim / peak
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.wav")
    sf.write(tmp, y, sr, subtype="PCM_16")
    tmp.replace(dst)
    return len(y) / sr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/listening.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gen_dir, max_s = Path(cfg["gen_dir"]), float(cfg["max_clip_seconds"])
    man = {it["id"]: it for it in read_jsonl(cfg["manifest"])}
    rng = random.Random(cfg["seed"])

    def pool(source: str, exclude_types=()) -> list[str]:
        ids = sorted(
            i
            for i, it in man.items()
            if it["source"] == source
            and it.get("type") not in exclude_types
            and usable(gen_dir, i, max_s)
        )
        rng.shuffle(ids)
        return ids

    used: set[str] = set()

    def take(ids: list[str], n: int) -> list[str]:
        out = [i for i in ids if i not in used][:n]
        if len(out) < n:
            raise SystemExit(f"not enough usable items: wanted {n}, got {len(out)}")
        used.update(out)
        return out

    pools = {
        "habibi_egy": pool("habibi_egy"),
        "fleurs_ar_eg": pool("fleurs_ar_eg"),
        "blind_codeswitch": pool("blind_codeswitch"),
        "blind_robustness": pool(
            "blind_robustness", tuple(cfg["cmos"].get("exclude_robustness_types", []))
        ),
        "blind_normalization": pool("blind_normalization"),
    }

    trials, clips = [], set()
    for other in cfg["cmos"]["comparisons"]:
        for block, n in cfg["cmos"]["per_block"].items():
            for item in take(pools[block], n):
                trials.append(
                    {
                        "kind": "cmos",
                        "comparison": other,
                        "block": block,
                        "item": item,
                        "systems": ["masry", other],
                    }
                )
                clips.update({("masry", item), (other, item)})
    for item in take(pools["habibi_egy"], cfg["cmos"]["attention_checks"]):
        trials.append(
            {
                "kind": "cmos",
                "comparison": "attention",
                "block": "habibi_egy",
                "item": item,
                "systems": ["masry", "masry"],
            }
        )
        clips.add(("masry", item))
    for kind, block, sec in (
        ("codeswitch", "blind_codeswitch", cfg["codeswitch"]),
        ("numbers", "blind_normalization", cfg["numbers"]),
    ):
        for item in take(pools[block], sec["items"]):
            for s in sec["systems"]:
                trials.append({"kind": kind, "block": block, "item": item, "systems": [s]})
                clips.add((s, item))

    for t in trials:
        t["text"] = man[t["item"]]["text"]

    out_audio = Path(cfg["audio_out"])
    durations = {}
    for s, item in sorted(clips):
        durations[f"{s}/{item}"] = round(
            loudness_match(
                gen_dir / s / f"{item}.wav",
                out_audio / f"{s}__{item}.wav",
                cfg["target_rms_dbfs"],
            ),
            2,
        )

    plan = {
        "seed": cfg["seed"],
        "config": args.config,
        "audio_dir": str(out_audio),
        "n_trials": len(trials),
        "n_clips": len(clips),
        "total_audio_seconds": round(
            sum(
                durations[f"{s}/{t['item']}"]
                for t in trials
                if t["kind"] == "cmos"
                for s in t["systems"]
            )
            + sum(
                durations[f"{t['systems'][0]}/{t['item']}"] for t in trials if t["kind"] != "cmos"
            ),
            1,
        ),
        "durations": durations,
        "trials": trials,
    }
    Path(cfg["plan_out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg["plan_out"]).write_text(json.dumps(plan, ensure_ascii=False, indent=1), "utf-8")
    kinds = {}
    for t in trials:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    print(f"plan: {kinds}, clips={len(clips)}, audio={plan['total_audio_seconds']} s")


if __name__ == "__main__":
    main()
