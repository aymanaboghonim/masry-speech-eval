"""Build the portable listening test: ONE self-contained HTML file with no server (CPU only).

    uv run python scripts/build_portable_listening.py --out <path.html>

It uses the same 22 trials and loudness-matched clips as listening test v2
(listening_test/plan.json, results/listening/audio_v2/). Clips are encoded as 48 kbps mono
MP3, which plays in every browser including iPhone Safari, and embedded as base64.

Blinding: the HTML holds only opaque clip codes (c01, c02, …) and trial codes (t01, …). The
mapping to systems and items is written ONLY to listening_portable/key.json in the repo.
Raters' order and A/B sides are randomized in the page per rater. Answers are read back with
scripts/collect_listening.py.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import subprocess
from pathlib import Path

PLAN = Path("listening_test/plan.json")
TEMPLATE = Path("listening_portable/template.html")
KEY = Path("listening_portable/key.json")
SEED = 20261215


def mp3_b64(wav: Path) -> str:
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(wav),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-b:a",
            "48k",
            "-f",
            "mp3",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return "data:audio/mpeg;base64," + base64.b64encode(out).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    audio_dir = Path(plan["audio_dir"])
    clips = sorted({(s, t["item"]) for t in plan["trials"] for s in t["systems"]})
    rng = random.Random(SEED)
    rng.shuffle(clips)
    code = {c: f"c{k + 1:02d}" for k, c in enumerate(clips)}
    trials, key_trials = [], {}
    order = list(plan["trials"])
    rng.shuffle(order)
    for k, t in enumerate(order):
        tc = f"t{k + 1:02d}"
        sys_a, sys_b = t["systems"]
        trials.append(
            {
                "t": tc,
                "text": t["text"],
                "a": code[(sys_a, t["item"])],
                "b": code[(sys_b, t["item"])],
            }
        )
        key_trials[tc] = {"item": t["item"], "block": t["block"], "comparison": t["comparison"]}
    audio = {code[c]: mp3_b64(audio_dir / f"{c[0]}__{c[1]}.wav") for c in clips}
    test_id = hashlib.sha256(json.dumps(trials, ensure_ascii=False).encode()).hexdigest()[:12]
    data = {"test_id": test_id, "trials": trials, "audio": audio}
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, ensure_ascii=False)
    )
    Path(a.out).write_text(html, encoding="utf-8")
    KEY.write_text(
        json.dumps(
            {
                "test_id": test_id,
                "plan_seed": plan["seed"],
                "build_seed": SEED,
                "clips": {v: {"system": k[0], "item": k[1]} for k, v in code.items()},
                "trials": key_trials,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"wrote {a.out} ({Path(a.out).stat().st_size / 2**20:.2f} MiB), test_id {test_id}, "
        f"{len(trials)} trials, {len(clips)} clips"
    )


if __name__ == "__main__":
    main()
