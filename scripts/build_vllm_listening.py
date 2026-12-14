"""Build the vLLM-Omni listening test: blind A/B, vLLM-Omni vs PyTorch merged bf16 (CPU only).

    uv run python scripts/build_vllm_listening.py --out <path.html>

Same merged weights on both sides, so the question is whether the vLLM-Omni serving path
(its own sampler and decoder) sounds different from the PyTorch path. The id says fp8,
but no layer was quantized (bf16 weights).

- 24 compared items: 14 everyday Egyptian sentences (of 50) + 10 code-switch (of 40), drawn
  with a fixed seed from items where both systems produced audio of <= MAX_S seconds.
- 2 hidden attention pairs: the same clip on both sides (expected score 0).
- Clips come from the full 175-item runs (results/gen_quant/{system}/{item}.wav): same texts and
  reference prompts, loudness-matched to -23 dBFS as in the earlier tests.
- Same page as the portable test (listening_portable/template.html); the HTML holds only opaque
  codes. The mapping is written only to listening_portable_vllm/key.json. Answers are read with
    LISTEN_KEY=listening_portable_vllm/key.json LISTEN_OUT=results/listening_vllm \
    LISTEN_TARGET=masry_vllm_omni_fp8 uv run python scripts/collect_listening.py <codes...>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import soundfile as sf

from build_listening import loudness_match
from build_portable_listening import mp3_b64

GEN = Path("results/gen_quant")
A, B = "masry_vllm_omni_fp8", "masry_merged_bf16"
AUDIO = Path("results/listening/audio_vllm")
TEMPLATE = Path("listening_portable/template.html")
KEY = Path("listening_portable_vllm/key.json")
SEED = 20261216
MAX_S = 12.0
N_DAILY, N_CS, N_ATT = 14, 10, 2


def usable(item: str) -> bool:
    for s in (A, B):
        rec = GEN / s / f"{item}.json"
        wav = GEN / s / f"{item}.wav"
        if not (rec.exists() and wav.exists()):
            return False
        if json.loads(rec.read_text(encoding="utf-8")).get("status") != "ok":
            return False
        if sf.info(wav).duration > MAX_S:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(SEED)
    texts = {}
    for f in (GEN / A).glob("*.json"):
        if f.name.startswith("_"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        texts[r["id"]] = r["text"]
    daily = sorted(i for i in texts if i.startswith("egy_daily_") and usable(i))
    cs = sorted(i for i in texts if i.startswith("cs_") and usable(i))
    pick_daily = rng.sample(daily, N_DAILY)
    pick_cs = rng.sample(cs, N_CS)
    plan = [
        {"item": i, "block": "egy_daily", "comparison": B, "systems": [A, B]} for i in pick_daily
    ]
    plan += [
        {"item": i, "block": "codeswitch", "comparison": B, "systems": [A, B]} for i in pick_cs
    ]
    # attention: one everyday + one code-switch item, same clip both sides (random system)
    att_items = [rng.choice(pick_daily), rng.choice(pick_cs)]
    for i in att_items:
        s = rng.choice([A, B])
        blk = "egy_daily" if i.startswith("egy_daily_") else "codeswitch"
        plan.append({"item": i, "block": blk, "comparison": "attention", "systems": [s, s]})
    for t in plan:
        if rng.random() < 0.5:
            t["systems"] = t["systems"][::-1]

    clips = sorted({(s, t["item"]) for t in plan for s in t["systems"]})
    seconds = 0.0
    for s, i in clips:
        seconds += loudness_match(GEN / s / f"{i}.wav", AUDIO / f"{s}__{i}.wav", -23.0)
    rng.shuffle(clips)
    code = {c: f"c{k + 1:02d}" for k, c in enumerate(clips)}
    rng.shuffle(plan)
    trials, key_trials = [], {}
    for k, t in enumerate(plan):
        tc = f"t{k + 1:02d}"
        sa, sb = t["systems"]
        trials.append(
            {
                "t": tc,
                "text": texts[t["item"]],
                "a": code[(sa, t["item"])],
                "b": code[(sb, t["item"])],
            }
        )
        key_trials[tc] = {"item": t["item"], "block": t["block"], "comparison": t["comparison"]}
    audio = {code[c]: mp3_b64(AUDIO / f"{c[0]}__{c[1]}.wav") for c in clips}
    test_id = hashlib.sha256(json.dumps(trials, ensure_ascii=False).encode()).hexdigest()[:12]
    data = {"test_id": test_id, "trials": trials, "audio": audio}
    html = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, ensure_ascii=False)
    )
    Path(args.out).write_text(html, encoding="utf-8")
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(
        json.dumps(
            {
                "test_id": test_id,
                "build_seed": SEED,
                "target": A,
                "other": B,
                "clips": {v: {"system": k[0], "item": k[1]} for k, v in code.items()},
                "trials": key_trials,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"wrote {args.out} ({Path(args.out).stat().st_size / 2**20:.2f} MiB), test_id {test_id}, "
        f"{len(trials)} trials, {len(clips)} clips, {seconds:.0f} s of audio"
    )


if __name__ == "__main__":
    main()
