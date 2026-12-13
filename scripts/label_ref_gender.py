"""Label the reference prompts' speaker gender from median F0 (heuristic, CPU only).

Habibi has no gender field. Cross-gender cloning conditions need one, so we estimate it:
median voiced F0 (librosa pYIN, 60-400 Hz) < 165 Hz -> "male", else "female". The F0
value is stored next to the label so the call can be audited; ambiguous values
(145-185 Hz) are flagged. Updates ``refs.jsonl`` in place (idempotent).

    uv run python scripts/label_ref_gender.py --refs data/testset/refs.jsonl
"""

from __future__ import annotations

import argparse

import librosa
import numpy as np

from masry_eval.jobs import atomic_write_text, read_jsonl

THRESHOLD_HZ = 165.0
AMBIGUOUS = (145.0, 185.0)


def median_f0(path: str) -> float:
    y, sr = librosa.load(path, sr=16000, mono=True)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=1024)
    v = f0[voiced & np.isfinite(f0)]
    return float(np.median(v)) if len(v) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="data/testset/refs.jsonl")
    args = ap.parse_args()
    refs = read_jsonl(args.refs)
    for r in refs:
        f0 = median_f0(r["path"])
        r["median_f0_hz"] = round(f0, 1)
        r["gender"] = "male" if f0 < THRESHOLD_HZ else "female"
        r["gender_method"] = f"median_f0_pyin<{THRESHOLD_HZ:.0f}Hz"
        r["gender_ambiguous"] = bool(AMBIGUOUS[0] <= f0 <= AMBIGUOUS[1])
        print(
            f"{r['id']}: f0={f0:6.1f} Hz -> {r['gender']}{' (ambiguous)' if r['gender_ambiguous'] else ''}"
        )
    atomic_write_text(
        args.refs, "".join(__import__("json").dumps(r, ensure_ascii=False) + "\n" for r in refs)
    )


if __name__ == "__main__":
    main()
