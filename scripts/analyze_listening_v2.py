"""Analyse the short blind listening test v2 (CMOS only; CPU only).

    uv run python scripts/analyze_listening_v2.py results/listening_v2/*.jsonl

Scores are side-corrected so that positive means Masry was preferred (−3..+3). Raters fail the
attention check if |score| > 1 on an identical pair. For each comparison × block the script
reports the mean with a 95% bootstrap CI, win/tie/loss counts and a two-sided sign test
(ties dropped). With one rater the results are anecdotal: they describe one listener.
Writes results/listening_v2/summary.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

RNG = np.random.default_rng(0)


def main() -> None:
    rows = {}
    for p in sys.argv[1:]:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                rows[(r["rater"], r["tid"])] = r  # last answer per trial wins
    rows = list(rows.values())
    raters = sorted({r["rater"] for r in rows})
    out = {"raters": raters, "n_answers": len(rows), "attention": {}, "cmos": {}, "comments": []}
    for r in rows:
        if r["comparison"] == "attention":
            out["attention"].setdefault(r["rater"], []).append(r["answer"]["score"])
    ok = {k for k, v in out["attention"].items() if all(abs(s) <= 1 for s in v)}
    groups = defaultdict(list)
    for r in rows:
        if r["comparison"] == "attention" or r["rater"] not in ok:
            continue
        s = r["answer"]["score"]
        val = s if r["sides"][1] == "masry" else -s
        for key in (f"{r['comparison']}|{r['block']}", f"{r['comparison']}|all"):
            groups[key].append(val)
        if r["answer"].get("comment"):
            out["comments"].append(
                {
                    "item": r["item"],
                    "block": r["block"],
                    "masry_side": "B" if r["sides"][1] == "masry" else "A",
                    "comparison": r["comparison"],
                    "score_masry": val,
                    "comment": r["answer"]["comment"],
                }
            )
    for key, v in sorted(groups.items()):
        x = np.asarray(v, float)
        boots = x[RNG.integers(0, len(x), (5000, len(x)))].mean(axis=1)
        win, tie, loss = int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())
        p = binomtest(win, win + loss).pvalue if win + loss else float("nan")
        out["cmos"][key] = {
            "n": len(x),
            "mean": float(x.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "win_tie_loss": [win, tie, loss],
            "sign_p": p,
        }
    out["note"] = (
        "ANECDOTAL: one rater; describes one listener's judgements."
        if len(raters) == 1
        else f"{len(raters)} raters"
    )
    Path("results/listening_v2/summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(out["note"], "| attention:", out["attention"])
    for k, v in out["cmos"].items():
        print(
            f"{k:32s} n={v['n']:2d} mean={v['mean']:+.2f} CI=[{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}]"
            f" W/T/L={v['win_tie_loss']} sign p={v['sign_p']:.3f}"
        )
    for c in out["comments"]:
        print("comment:", c)


if __name__ == "__main__":
    main()
