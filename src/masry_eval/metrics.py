"""Metric definitions (pure Python / numpy, unit-tested).

All error rates are computed on normalized text (``textnorm.normalize``) unless a ``raw``
variant is requested. Corpus-level rates are reported both as the mean of per-item rates
(used for bootstrap CIs and paired tests) and as pooled edits / pooled reference length.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .textnorm import latin_tokens, normalize


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance (unit costs)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str, *, norm: bool = True) -> tuple[int, int]:
    """Return (edits, ref_len) on characters; spaces are kept as characters."""
    if norm:
        ref, hyp = normalize(ref), normalize(hyp)
    return edit_distance(ref, hyp), len(ref)


def wer(ref: str, hyp: str, *, norm: bool = True) -> tuple[int, int]:
    if norm:
        ref, hyp = normalize(ref), normalize(hyp)
    r, h = ref.split(), hyp.split()
    return edit_distance(r, h), len(r)


def rate(pair: tuple[int, int]) -> float:
    e, n = pair
    return e / n if n else float(e > 0)


def best_variant(hyp: str, variants: Sequence[str]) -> dict:
    """Normalization items: pass if the normalized hypothesis equals ANY normalized variant;
    also return the minimum CER over variants (by design, docs/methodology.md)."""
    h = normalize(hyp)
    norm_vars = [normalize(v) for v in variants]
    cers = [rate((edit_distance(v, h), len(v))) for v in norm_vars]
    i = int(np.argmin(cers))
    return {"exact_match": h in norm_vars, "best_cer": cers[i], "best_variant": i}


def english_token_recall(ref_text: str, hyp: str) -> tuple[int, int]:
    """(found, total) of the reference's Latin-script tokens present verbatim (case-
    insensitive) in the hypothesis. Only meaningful with an ASR that can emit Latin script."""
    want = latin_tokens(ref_text)
    have = set(latin_tokens(hyp))
    return sum(t in have for t in want), len(want)


# --- statistics ---------------------------------------------------------------------------


def bootstrap_ci(x, *, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean. NaNs are dropped."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_test(a, b, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired comparison of per-item scores a vs b (same items, same order).

    Returns mean difference (a - b) with a bootstrap 95% CI, and a two-sided Wilcoxon
    signed-rank p-value (zero differences dropped, 'wilcox' zero method)."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    mean, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    p = float("nan")
    if np.any(d != 0):
        p = float(wilcoxon(d, zero_method="wilcox").pvalue)
    return {"n": int(ok.sum()), "mean_diff": mean, "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p}
