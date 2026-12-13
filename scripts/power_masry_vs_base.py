"""Power analysis and pooled test for Masry vs base on clean Egyptian text (CPU only).

    uv run python scripts/power_masry_vs_base.py

1. Power: resamples the observed per-item paired differences (Masry − base) on the v2 everyday
   set. For each n it estimates the probability that a paired Wilcoxon test is significant at
   0.05/5 (Bonferroni over 5 primary metrics, a conservative stand-in for Holm).
2. Pooled pre-specified clean set: v2 everyday (50) + v1 blind robustness (30) + v1 Habibi EGY
   items not flagged by scripts/flag_text_quality.py (55). FLEURS (MSA) and code-switch items
   (ASR references unusable) are excluded. Paired Wilcoxon per metric, Holm over the 5 metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["cer_w2v", "cer_whisper", "sim", "utmos22", "dnsmos_ovr"]
K = len(METRICS)
RNG = np.random.default_rng(0)


def paired(df: pd.DataFrame, m: str) -> np.ndarray:
    w = df[df.system.isin(["masry", "voxcpm2_base"])].pivot(index="id", columns="system", values=m)
    w = w.dropna()
    return (w["masry"] - w["voxcpm2_base"]).to_numpy(float)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main() -> None:
    v2 = pd.read_csv("results/v2/per_item.csv")
    v2 = v2[v2.source == "egy_daily"]
    v1 = pd.read_csv("results/per_item.csv")
    flags = pd.read_csv("results/text_quality_flags.csv")[["id", "flagged"]]
    v1 = v1.merge(flags, on="id", how="left")
    v1 = v1[(v1.source == "blind_robustness") | ((v1.source == "habibi_egy") & ~v1.flagged)]

    print("== Power (resampling v2 everyday diffs; Wilcoxon at alpha 0.05/5)")
    grid = [50, 75, 100, 150, 200, 300]
    print("metric        " + " ".join(f"n={n:>4}" for n in grid))
    for m in METRICS:
        d = paired(v2, m)
        row = []
        for n in grid:
            hits = sum(
                wilcoxon(RNG.choice(d, n, replace=True)).pvalue < 0.05 / K for _ in range(1000)
            )
            row.append(hits / 1000)
        print(f"{m:13s} " + " ".join(f"{p:6.2f}" for p in row) + f"   (effect {d.mean():+.3f})")

    print("\n== Pooled clean set (v2 everyday + v1 robustness + v1 clean Habibi EGY)")
    pool = pd.concat([v2, v1.drop(columns="flagged")])
    ps, diffs = [], []
    for m in METRICS:
        d = paired(pool, m)
        ps.append(wilcoxon(d).pvalue)
        diffs.append((len(d), d.mean()))
    for m, p, ph, (n, mean) in zip(METRICS, ps, holm(ps), diffs, strict=True):
        print(f"{m:13s} n={n} diff={mean:+.3f} p={p:.2g} p_holm={ph:.2g}")


if __name__ == "__main__":
    main()
