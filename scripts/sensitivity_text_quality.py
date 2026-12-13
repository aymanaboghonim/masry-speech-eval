"""Sensitivity of the headline metrics to test-text quality (CPU only).

    uv run python scripts/sensitivity_text_quality.py

Run after scripts/aggregate.py and scripts/flag_text_quality.py. It splits the clean-reference
items (habibi_egy, fleurs_ar_eg, blind_robustness) that have audio from all three systems
into four subsets:

- well_formed_egy: unflagged Habibi EGY plus blind robustness (Egyptian, well-formed text);
- habibi_clean / habibi_flagged: Habibi EGY split by the text-quality flags;
- fleurs_msa: FLEURS (read MSA).

For each subset it reports the per-system mean with a 95% bootstrap CI, and paired
Masry-minus-other differences with a 95% paired-bootstrap CI and a Wilcoxon p-value. Writes
results/sensitivity_text_quality.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["cer_w2v", "cer_whisper", "sim", "utmos22", "dnsmos_ovr", "hallucination"]
SYSTEMS = ["masry", "voxcpm2_base", "habibi_tts"]
LOWER_BETTER = {"cer_w2v", "cer_whisper", "hallucination"}
RNG = np.random.default_rng(0)
B = 5000


def ci(x: np.ndarray) -> tuple[float, float]:
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main() -> None:
    df = pd.read_csv("results/per_item.csv")
    flags = pd.read_csv("results/text_quality_flags.csv")[["id", "flagged"]]
    df = df[df.system.isin(SYSTEMS)].merge(flags, on="id", how="left")
    df = df[df.source.isin(["habibi_egy", "fleurs_ar_eg", "blind_robustness"])]
    have = df.groupby("id").system.nunique()
    df = df[df.id.isin(have[have == len(SYSTEMS)].index)]
    subsets = {
        "well_formed_egy": (df.source == "blind_robustness")
        | ((df.source == "habibi_egy") & ~df.flagged),
        "habibi_clean": (df.source == "habibi_egy") & ~df.flagged,
        "habibi_flagged": (df.source == "habibi_egy") & df.flagged,
        "fleurs_msa": df.source == "fleurs_ar_eg",
        "all_clean_ref": df.source.notna(),
    }
    rows = []
    for name, mask in subsets.items():
        sub = df[mask]
        for m in METRICS:
            wide = sub.pivot(index="id", columns="system", values=m).dropna()
            n = len(wide)
            for s in SYSTEMS:
                x = wide[s].to_numpy(float)
                lo, hi = ci(x)
                rows.append(
                    {
                        "subset": name,
                        "metric": m,
                        "kind": "mean",
                        "system": s,
                        "n": n,
                        "value": x.mean(),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p": np.nan,
                    }
                )
            for other in ("voxcpm2_base", "habibi_tts"):
                d = (wide["masry"] - wide[other]).to_numpy(float)
                lo, hi = ci(d)
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                rows.append(
                    {
                        "subset": name,
                        "metric": m,
                        "kind": "diff",
                        "system": f"masry-{other}",
                        "n": n,
                        "value": d.mean(),
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "p": p,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv("results/sensitivity_text_quality.csv", index=False)

    for name in subsets:
        print(f"\n== {name}")
        for m in METRICS:
            r = out[(out.subset == name) & (out.metric == m)]
            means = r[r.kind == "mean"].set_index("system")
            order = sorted(SYSTEMS, key=lambda s: means.value[s], reverse=m not in LOWER_BETTER)
            diffs = r[r.kind == "diff"].set_index("system")
            dtxt = "  ".join(
                f"{k}: {v.value:+.3f} [{v.ci_lo:+.3f},{v.ci_hi:+.3f}] p={v.p:.3g}"
                for k, v in diffs.iterrows()
            )
            mtxt = " ".join(f"{s}={means.value[s]:.3f}" for s in SYSTEMS)
            print(f"{m:13s} n={int(means.n.iloc[0]):3d} {mtxt}  rank={'>'.join(order)}  {dtxt}")


if __name__ == "__main__":
    main()
