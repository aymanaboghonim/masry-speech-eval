"""Short blind listening test v2 (CMOS only, about 12 minutes) on clean texts (CPU only).

    uv run python scripts/build_listening_v2.py

Draws with a fixed seed, with no item reused:
- everyday Egyptian items (test set v2, results/gen_v2): 5 Masry-vs-base and 5 Masry-vs-Habibi;
- code-switch items (blind set, results/gen): 5 Masry-vs-base and 5 Masry-vs-Habibi;
- 2 attention checks (an identical clip on both sides).

Only items where all three systems produced audio of at most 10 s are eligible. Clips are
loudness-matched as in v1 (scripts/build_listening.py). Writes listening_test/plan.json
(the v1 plan is kept as listening_test/plan_v1.json) and results/listening/audio_v2/.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from build_listening import gen_record, loudness_match

SEED = 20261214
MAX_S = 10.0
SYSTEMS = ("masry", "voxcpm2_base", "habibi_tts")
AUDIO = Path("results/listening/audio_v2")
BLOCKS = [  # (block, gen_dir, manifest, source)
    ("egy_daily", Path("results/gen_v2"), Path("data/testset/v2/manifest.jsonl"), "egy_daily"),
    (
        "blind_codeswitch",
        Path("results/gen"),
        Path("data/testset/manifest.jsonl"),
        "blind_codeswitch",
    ),
]
PER = 5  # items per (block, comparison)


def usable(gen: Path, item: str) -> bool:
    for s in SYSTEMS:
        r = gen_record(gen, s, item)
        if r is None or (r.get("audio_seconds") or 1e9) > MAX_S:
            return False
    return True


def main() -> None:
    rng = random.Random(SEED)
    trials, clips = [], set()
    for block, gen, man_path, source in BLOCKS:
        man = [json.loads(x) for x in man_path.read_text(encoding="utf-8").splitlines() if x]
        ids = sorted(it["id"] for it in man if it["source"] == source and usable(gen, it["id"]))
        text = {it["id"]: it["text"] for it in man}
        rng.shuffle(ids)
        need = 2 * PER + (2 if block == "egy_daily" else 0)
        if len(ids) < need:
            raise SystemExit(f"{block}: only {len(ids)} usable items, need {need}")
        picks = iter(ids)
        for other in ("voxcpm2_base", "habibi_tts"):
            for _ in range(PER):
                i = next(picks)
                trials.append(
                    {
                        "kind": "cmos",
                        "comparison": other,
                        "block": block,
                        "item": i,
                        "systems": ["masry", other],
                        "text": text[i],
                        "gen": str(gen),
                    }
                )
                clips |= {(gen, "masry", i), (gen, other, i)}
        if block == "egy_daily":
            for _ in range(2):
                i = next(picks)
                trials.append(
                    {
                        "kind": "cmos",
                        "comparison": "attention",
                        "block": block,
                        "item": i,
                        "systems": ["masry", "masry"],
                        "text": text[i],
                        "gen": str(gen),
                    }
                )
                clips.add((gen, "masry", i))
    seconds = 0.0
    for gen, s, i in sorted(clips):
        seconds += loudness_match(gen / s / f"{i}.wav", AUDIO / f"{s}__{i}.wav", -23.0)
    plan_p = Path("listening_test/plan.json")
    v1 = Path("listening_test/plan_v1.json")
    if plan_p.exists() and not v1.exists():
        plan_p.replace(v1)
    plan = {
        "version": 2,
        "seed": SEED,
        "audio_dir": str(AUDIO),
        "n_trials": len(trials),
        "n_clips": len(clips),
        "total_clip_seconds": round(seconds, 1),
        "trials": trials,
    }
    plan_p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"v2 plan: {len(trials)} trials, {len(clips)} clips, {seconds:.0f} s of distinct audio")


if __name__ == "__main__":
    main()
