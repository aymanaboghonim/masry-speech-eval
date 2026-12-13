"""Analyse blind listening-test answers (CPU only).

    uv run python scripts/analyze_listening.py [--exclude-rater NAME ...]

Reads results/listening/*.jsonl (one file per rater session; the last answer per trial wins)
and writes results/listening/summary.json and prints a short report.

- CMOS: scores are side-corrected so that a positive value means Masry was preferred.
  Mean with a 95% bootstrap CI over trials (resampling raters too when there are several).
- Attention checks: identical clip on both sides; a rater passes if |score| <= 1 on all.
- Code-switch: per system, share of "all/most/few/none" for English pronunciation and mean
  naturalness (1-5). Numbers: per system, share of yes/partly/no. Own voice: mean SMOS.

With one rater every number is anecdotal: it describes that listener, not listeners.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

IN = Path("results/listening")


def load(exclude: set[str]) -> list[dict]:
    last: dict[tuple[str, str], dict] = {}
    for p in sorted(IN.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                if r["rater"] not in exclude:
                    last[(r["rater"], r["tid"])] = r
    return list(last.values())


def boot(values: list[float], groups: list[str], n: int = 2000, seed: int = 0):
    """Mean with a percentile bootstrap CI; two-level (raters, then trials) when >1 rater."""
    x = np.asarray(values, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    raters = np.unique(g)
    by = {r: x[g == r] for r in raters}
    stats = []
    for _ in range(n):
        rs = rng.choice(raters, len(raters)) if len(raters) > 1 else raters
        sample = np.concatenate([rng.choice(by[r], len(by[r])) for r in rs])
        stats.append(sample.mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"n": int(len(x)), "mean": float(x.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-rater", nargs="*", default=["zz_selftest"])
    a = ap.parse_args()
    rows = load(set(a.exclude_rater))
    raters = sorted({r["rater"] for r in rows})
    out: dict = {"raters": raters, "n_raters": len(raters), "n_answers": len(rows)}

    # attention checks
    att = defaultdict(list)
    for r in rows:
        if r["kind"] == "cmos" and r["comparison"] == "attention":
            att[r["rater"]].append(r["answer"]["score"])
    out["attention"] = {
        k: {"scores": v, "pass": all(abs(s) <= 1 for s in v)} for k, v in att.items()
    }
    ok_raters = {k for k, v in out["attention"].items() if v["pass"]} | (set(raters) - set(att))

    # CMOS (positive = Masry preferred)
    cm = defaultdict(lambda: ([], []))
    for r in rows:
        if r["kind"] != "cmos" or r["comparison"] == "attention" or r["rater"] not in ok_raters:
            continue
        s = r["answer"]["score"]
        masry_on_b = r["sides"][1] == "masry"
        val = s if masry_on_b else -s
        for key in (r["comparison"], f"{r['comparison']}|{r['block']}"):
            cm[key][0].append(val)
            cm[key][1].append(r["rater"])
    out["cmos_masry_minus_other"] = {k: boot(v, g) for k, (v, g) in sorted(cm.items())}

    # code-switch
    cs = defaultdict(lambda: {"english": defaultdict(int), "nat": [], "who": []})
    for r in rows:
        if r["kind"] == "codeswitch" and r["rater"] in ok_raters:
            d = cs[r["sides"][0]]
            d["english"][r["answer"]["english"]] += 1
            d["nat"].append(r["answer"]["naturalness"])
            d["who"].append(r["rater"])
    out["codeswitch"] = {
        s: {
            "english_share": {k: v / max(1, len(d["nat"])) for k, v in d["english"].items()},
            "english_all_or_most": (d["english"]["all"] + d["english"]["most"])
            / max(1, len(d["nat"])),
            "naturalness": boot(d["nat"], d["who"]),
        }
        for s, d in sorted(cs.items())
    }

    # numbers
    nu = defaultdict(lambda: defaultdict(int))
    wrong = defaultdict(list)
    for r in rows:
        if r["kind"] == "numbers" and r["rater"] in ok_raters:
            nu[r["sides"][0]][r["answer"]["correct"]] += 1
            if r["answer"].get("what_wrong"):
                wrong[r["sides"][0]].append({"item": r["item"], "note": r["answer"]["what_wrong"]})
    out["numbers"] = {
        s: {k: v / sum(d.values()) for k, v in d.items()} | {"n": sum(d.values())}
        for s, d in sorted(nu.items())
    }
    out["numbers_notes"] = wrong

    # own voice
    ov = defaultdict(lambda: ([], []))
    for r in rows:
        if r["kind"] == "own_voice" and r["rater"] in ok_raters:
            ov[r["sides"][0]][0].append(r["answer"]["similarity"])
            ov[r["sides"][0]][1].append(r["rater"])
    out["own_voice_smos"] = {s: boot(v, g) for s, (v, g) in sorted(ov.items())}
    out["note"] = (
        "ANECDOTAL: one rater. These numbers describe one listener's judgements."
        if len(raters) == 1
        else f"{len(raters)} raters; CIs resample raters and trials."
    )
    (IN / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")

    print(out["note"])
    print("attention:", {k: v["pass"] for k, v in out["attention"].items()})
    for k, v in out["cmos_masry_minus_other"].items():
        if v and "|" not in k:
            print(
                f"CMOS masry - {k}: {v['mean']:+.2f} "
                f"[{v['ci_lo']:+.2f}, {v['ci_hi']:+.2f}] n={v['n']}"
            )
    for s, v in out["codeswitch"].items():
        nat = v["naturalness"]
        print(
            f"codeswitch {s}: English all/most {v['english_all_or_most']:.0%}, "
            f"naturalness {nat['mean']:.2f} [{nat['ci_lo']:.2f}, {nat['ci_hi']:.2f}]"
        )
    for s, v in out["numbers"].items():
        print(
            f"numbers {s}: " + ", ".join(f"{k} {v.get(k, 0):.0%}" for k in ("yes", "partly", "no"))
        )
    for s, v in out["own_voice_smos"].items():
        if v:
            print(f"own voice {s}: SMOS {v['mean']:.2f} [{v['ci_lo']:.2f}, {v['ci_hi']:.2f}]")


if __name__ == "__main__":
    main()
