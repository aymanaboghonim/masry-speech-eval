"""Collect and analyse answers from the portable listening test (CPU only).

    uv run python scripts/collect_listening.py ANSWERS...

ANSWERS can be any mix of:
  * answers_<name>.json files downloaded from the page (or a folder of them);
  * .txt files with one pasted answer code per line (base64 JSON from the end screen);
  * a .json list of documents exported from the artifact's "responses" collection.

Codes are decoded with listening_portable/key.json, which is the only place mapping clip codes to
systems. Answers from a different test build (test_id mismatch) are rejected.

Scores are side-corrected so that positive means Masry was preferred (−3..+3). Raters who fail an
attention check (|score| > 1 on an identical pair) are excluded from pooled results.
  * Per rater: mean CMOS and win/tie/loss for each comparison.
  * Pooled: mean CMOS with a two-level bootstrap (raters, then trials within rater), win/tie/loss
    over all trials, and a sign test over per-rater means (one vote per rater).
Writes results/listening_portable/summary.json and trials.csv; prints a report.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

# Defaults: the portable Masry test. Other builds (e.g. the vLLM-Omni test) set
# LISTEN_KEY / LISTEN_OUT / LISTEN_TARGET; "masry_score" is then the TARGET system's score.
KEY = json.loads(
    Path(os.environ.get("LISTEN_KEY", "listening_portable/key.json")).read_text(encoding="utf-8")
)
OUT = Path(os.environ.get("LISTEN_OUT", "results/listening_portable"))
TARGET = os.environ.get("LISTEN_TARGET", "masry")
if "--include-failed" in sys.argv:
    OUT = OUT / "sensitivity_include_failed"
RNG = np.random.default_rng(0)


def load(paths: list[str]) -> list[dict]:
    subs = []
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.glob("*.json")) + sorted(p.glob("*.txt")) if p.is_dir() else [p]
    for f in files:
        raw = f.read_text(encoding="utf-8").strip()
        if f.suffix == ".txt":
            for line in raw.splitlines():
                line = "".join(line.split())
                if line:
                    subs.append(
                        json.loads(base64.b64decode(line + "=" * (-len(line) % 4)).decode("utf-8"))
                    )
        else:
            d = json.loads(raw)
            subs += d if isinstance(d, list) else [d]
    return subs


def decode(sub: dict) -> list[dict]:
    if sub.get("test_id") != KEY["test_id"]:
        raise SystemExit(
            f"answer from another test build: {sub.get('test_id')} != {KEY['test_id']}"
        )
    rater = sub["rater"]["name"].strip()
    rows = []
    for tc, a in sub["answers"].items():
        t = KEY["trials"][tc]
        sa, sb = KEY["clips"][a["a"]]["system"], KEY["clips"][a["b"]]["system"]
        if t["comparison"] == "attention":
            masry_score = None
        else:
            masry_score = a["s"] if sb == TARGET else -a["s"]
        rows.append(
            {
                "rater": rater,
                "uid": sub.get("id") or sub.get("uid") or rater,
                "trial": tc,
                "item": t["item"],
                "block": t["block"],
                "comparison": t["comparison"],
                "side_a": sa,
                "side_b": sb,
                "score": a["s"],
                "masry_score": masry_score,
                "comment": a.get("c", ""),
                "seconds": a.get("sec"),
                "native": sub["rater"].get("native"),
                "city": sub["rater"].get("city"),
                "headphones": sub["rater"].get("headphones"),
            }
        )
    return rows


def wtl(x: np.ndarray) -> list[int]:
    return [int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())]


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--include-failed"]
    include_failed = "--include-failed" in sys.argv  # sensitivity analysis only
    subs = load(args)
    rows, seen = [], {}
    for s in subs:  # keep the most complete submission per rater uid
        r = decode(s)
        uid = r[0]["uid"] if r else s.get("id")
        if uid not in seen or len(r) > len(seen[uid]):
            seen[uid] = r
    for r in seen.values():
        rows += r
    raters = sorted({r["uid"] for r in rows})
    att = defaultdict(list)
    for r in rows:
        if r["comparison"] == "attention":
            att[r["uid"]].append(r["score"])
    passed = {u for u in raters if att[u] and all(abs(s) <= 1 for s in att[u])}
    if include_failed:
        passed = set(raters)
    names = {r["uid"]: r["rater"] for r in rows}
    info = {
        u: {k: next(r[k] for r in rows if r["uid"] == u) for k in ("native", "city", "headphones")}
        for u in raters
    }

    per_rater: dict = {}
    data: dict = defaultdict(lambda: defaultdict(list))  # comparison|block -> uid -> scores
    for r in rows:
        if r["masry_score"] is None:
            continue
        for key in (f"{r['comparison']}|{r['block']}", f"{r['comparison']}|all"):
            data[key][r["uid"]].append(r["masry_score"])
    for u in raters:
        per_rater[names[u]] = {
            "attention": att[u],
            "passed": u in passed,
            **info[u],
            "cmos": {
                k: {
                    "n": len(v[u]),
                    "mean": float(np.mean(v[u])),
                    "win_tie_loss": wtl(np.array(v[u])),
                }
                for k, v in sorted(data.items())
                if u in v
            },
        }

    pooled = {}
    for key, by in sorted(data.items()):
        groups = [np.asarray(by[u], float) for u in raters if u in passed and u in by]
        if not groups:
            continue
        allx = np.concatenate(groups)
        boots = []
        for _ in range(5000):
            pick = RNG.integers(0, len(groups), len(groups))
            boots.append(
                np.mean(
                    [
                        groups[i][RNG.integers(0, len(groups[i]), len(groups[i]))].mean()
                        for i in pick
                    ]
                )
            )
        means = np.array([g.mean() for g in groups])
        up, down = int((means > 0).sum()), int((means < 0).sum())
        pooled[key] = {
            "n_raters": len(groups),
            "n_trials": len(allx),
            "mean_of_rater_means": float(means.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "win_tie_loss_trials": wtl(allx),
            "raters_prefer_masry_vs_other": [up, down],
            "rater_sign_p": binomtest(up, up + down).pvalue if up + down else None,
        }

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "test_id": KEY["test_id"],
        "n_raters": len(raters),
        "n_passed_attention": len(passed),
        "note": "ANECDOTAL (fewer than 3 raters)" if len(passed) < 3 else "",
        "pooled": pooled,
        "per_rater": per_rater,
        "comments": [
            {k: r[k] for k in ("rater", "trial", "comparison", "block", "masry_score", "comment")}
            for r in rows
            if r["comment"]
        ],
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"raters {len(raters)}, passed attention {len(passed)} {summary['note']}")
    for name, pr in per_rater.items():
        print(
            f"  {name}: attention {pr['attention']} {'ok' if pr['passed'] else 'FAIL'}, "
            f"native={pr['native']} city={pr['city']} headphones={pr['headphones']}"
        )
    for k, v in pooled.items():
        print(
            f"{k:32s} raters={v['n_raters']} trials={v['n_trials']:3d} "
            f"mean={v['mean_of_rater_means']:+.2f} CI=[{v['ci'][0]:+.2f},{v['ci'][1]:+.2f}] "
            f"W/T/L={v['win_tie_loss_trials']} raters+/-={v['raters_prefer_masry_vs_other']} "
            f"p={v['rater_sign_p']}"
        )
    for c in summary["comments"]:
        print("comment:", c)


if __name__ == "__main__":
    main()
