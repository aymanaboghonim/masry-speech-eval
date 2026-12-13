"""Section d of the listening test: clone the rater's own voice (see docs/listening_test.md).

    uv run python scripts/own_voice.py jobs    # pick items, write results/own_voice/jobs.jsonl
    # then generate with the existing generators (GPU, one model at a time):
    #   generate.py --jobs results/own_voice/jobs.jsonl --output-dir results/own_voice/gen
    #   generate_habibi.py --jobs ... --output-dir results/own_voice/gen
    uv run python scripts/own_voice.py plan    # loudness-match + listening_test/plan_own_voice.json

The reference recording is read once from the configured Windows path and kept under
data/refs/own/ (gitignored). Its transcript is the one in configs/listening.yaml, with the
one correction noted there (checked against the Egyptian ASR).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_listening import loudness_match  # noqa: E402
from masry_eval.jobs import read_jsonl  # noqa: E402

CFG = Path("configs/listening.yaml")
REF_WAV = Path("data/refs/own/ayman_ref_24k.wav")
OUT = Path("results/own_voice")
AUDIO = Path("results/listening/audio_own_voice")


def jobs(cfg: dict) -> None:
    ov = cfg["own_voice"]
    man = {it["id"]: it for it in read_jsonl(cfg["manifest"])}
    plan = json.loads(Path(cfg["plan_out"]).read_text(encoding="utf-8"))
    used = {t["item"] for t in plan["trials"]}
    rng = random.Random(cfg["seed"] + 1)

    def pick(source, n, types=None):
        ids = sorted(
            i
            for i, it in man.items()
            if it["source"] == source
            and i not in used
            and (types is None or it.get("type") in types)
            and len(it["text"]) <= 120
        )
        rng.shuffle(ids)
        return ids[:n]

    items = pick("blind_codeswitch", ov["codeswitch_items"]) + pick(
        "blind_robustness", ov["plain_items"], {"intonation", "no_punctuation"}
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "jobs.jsonl").open("w", encoding="utf-8") as f:
        for i in items:
            seed = int(hashlib.sha256(f"{cfg['seed']}:own:{i}".encode()).hexdigest()[:8], 16)
            f.write(
                json.dumps(
                    {
                        "id": i,
                        "source": man[i]["source"],
                        "text": man[i]["text"],
                        "ref_id": "own_voice",
                        "ref_path": str(REF_WAV.resolve()),
                        "ref_text": ov["transcript_used"],
                        "seed": seed & 0x7FFFFFFF,
                        "condition": "own_voice",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print("own-voice items:", items)


def plan(cfg: dict) -> None:
    trials = []
    for j in read_jsonl(OUT / "jobs.jsonl"):
        for s in cfg["own_voice"]["systems"]:
            rec = OUT / "gen" / s / f"{j['id']}.json"
            if not rec.exists() or json.loads(rec.read_text(encoding="utf-8"))["status"] != "ok":
                raise SystemExit(f"missing generation: {s}/{j['id']}")
            loudness_match(
                OUT / "gen" / s / f"{j['id']}.wav",
                AUDIO / f"{s}__{j['id']}.wav",
                cfg["target_rms_dbfs"],
            )
            trials.append(
                {
                    "kind": "own_voice",
                    "block": j["source"],
                    "item": j["id"],
                    "systems": [s],
                    "text": j["text"],
                }
            )
    p = Path("listening_test/plan_own_voice.json")
    p.write_text(
        json.dumps({"audio_dir": str(AUDIO), "trials": trials}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"wrote {p}: {len(trials)} trials")


if __name__ == "__main__":
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    {"jobs": jobs, "plan": plan}[sys.argv[1]](cfg)
