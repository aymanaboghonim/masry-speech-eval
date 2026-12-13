"""Join generation records and scores into per-item and summary tables (CPU only).

    uv run python scripts/aggregate.py

Writes:
  results/per_item.csv          one row per (system, item) with every metric
  results/summary.csv           mean + bootstrap 95% CI per (system, group, metric)
  results/paired.csv            paired tests Masry vs each other system per (group, metric)
  results/summary.json          the above plus counts, hallucination and outlier rates
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from masry_eval.jobs import read_jsonl
from masry_eval.metrics import (
    best_variant,
    bootstrap_ci,
    cer,
    english_token_recall,
    paired_test,
    rate,
    wer,
)

# AGG_* env vars run the same aggregation on test set v2 (scripts/run_all.sh stage v2_aggregate)
GEN = Path(os.environ.get("AGG_GEN", "results/gen"))
SCORES = Path(os.environ.get("AGG_SCORES", "results/scores"))
OUT = Path(os.environ.get("AGG_OUT", "results"))
MANIFEST = Path(os.environ.get("AGG_MANIFEST", "data/testset/manifest.jsonl"))
HALLUCINATION_CER = 0.5
# Normalization "pass": best-variant CER (Egyptian wav2vec2) <= 0.10. By design: about twice
# the ASR's own CER on real Egyptian speech (ground truth ~0.05), so the item passes when the
# number/date/unit was read as one of the accepted spoken forms up to ordinary ASR noise.
# Sentence-level exact match is also reported but is ~0 for every system (any ASR slip fails
# it); Whisper writes digits, so it cannot score spoken forms and is not used for this.
NORM_PASS_CER = 0.10
METRICS = [
    "cer_w2v",
    "wer_w2v",
    "cer_whisper",
    "wer_whisper",
    "cer_w2v_uncapped",
    "cer_whisper_uncapped",
    "norm_exact_w2v",
    "norm_pass_w2v",
    "norm_exact_whisper",
    "en_recall_whisper",
    "sim",
    "utmos22",
    "utmosv2",
    "dnsmos_ovr",
    "hallucination",
    "rtf",
]
LOWER_IS_BETTER = {
    "cer_w2v",
    "wer_w2v",
    "cer_whisper",
    "wer_whisper",
    "cer_w2v_uncapped",
    "cer_whisper_uncapped",
    "hallucination",
    "rtf",
}
# Per-item error rates are capped at 1.0 for the headline means. A looping ASR hypothesis
# (Whisper repeats a phrase on unintelligible audio) can give CER > 40 on one item and
# would otherwise dominate a mean over 40 items; the uncapped values are kept as
# *_uncapped columns, and "hallucination" counts the failures separately.
CAP = 1.0
# Paired tests are reported for every metric, but the Holm family contains only the primary
# quality metrics; the uncapped CERs duplicate the capped ones, and rtf / duration_outlier
# are descriptive (review finding 8, docs/review.md).
HOLM_FAMILY = {
    "cer_w2v",
    "wer_w2v",
    "cer_whisper",
    "wer_whisper",
    "norm_pass_w2v",
    "en_recall_whisper",
    "sim",
    "utmos22",
    "utmosv2",
    "dnsmos_ovr",
    "hallucination",
}
NO_PAIRED = {"cer_w2v_uncapped", "cer_whisper_uncapped"}
# Blocks whose references are pure Arabic text read as written; ASR-based failure rates are
# only meaningful here (code-switch references contain English the Egyptian ASR cannot spell,
# normalization references are spoken-form variants).
CLEAN_SOURCES = ("habibi_egy", "fleurs_ar_eg", "blind_robustness", "egy_daily")


def load_scores(scorer: str) -> dict[tuple[str, str], dict]:
    d = {}
    for p in (SCORES / scorer).glob("*.jsonl") if (SCORES / scorer).exists() else []:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                if (p.stem, r["id"]) in d:
                    raise ValueError(f"duplicate score row: {scorer}/{p.stem} {r['id']}")
                d[(p.stem, r["id"])] = r
    return d


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (NaN-aware)."""
    out = pd.Series(np.nan, index=p.index)
    v = p.dropna().sort_values()
    m, running = len(v), 0.0
    for i, (idx, pv) in enumerate(v.items()):
        running = max(running, min(1.0, (m - i) * pv))
        out[idx] = running
    return out


def group_of(it: dict) -> str:
    if it["source"] == "clone_condition":
        return f"clone:{it['condition']}"
    if it["source"] == "blind_robustness":
        return f"robustness:{it['type']}"
    return it["source"]


def build_rows() -> pd.DataFrame:
    man = {it["id"]: it for it in read_jsonl(MANIFEST)}
    w2v, wsp = load_scores("asr_w2v_egy"), load_scores("asr_whisper")
    sim, u22, u2, dns = (load_scores(s) for s in ("sim", "utmos22", "utmosv2", "dnsmos"))
    keys = set()
    for sysdir in GEN.iterdir() if GEN.exists() else []:
        for js in sysdir.glob("*.json"):
            if not js.name.startswith("_"):
                rec = json.loads(js.read_text(encoding="utf-8"))
                if rec.get("status") == "ok":
                    keys.add((sysdir.name, js.stem, rec.get("audio_seconds"), rec.get("rtf")))
    for k in w2v:
        if k[0] == "ground_truth":
            keys.add((k[0], k[1], None, None))

    rows = []
    for system, iid, audio_s, rtf_ in sorted(keys, key=lambda k: (k[0], k[1])):
        it = man.get(iid)
        if it is None:
            continue
        row = {
            "system": system,
            "id": iid,
            "source": it["source"],
            "group": group_of(it),
            "audio_seconds": audio_s,
            "rtf": rtf_,
        }
        for tag, sc in (("w2v", w2v), ("whisper", wsp)):
            r = sc.get((system, iid))
            if r is None:
                continue
            hyp = r["hyp"]
            row[f"hyp_{tag}"] = hyp
            if it["source"] == "blind_normalization":
                bv = best_variant(hyp, it["spoken"])
                row[f"norm_exact_{tag}"] = float(bv["exact_match"])
                if tag == "w2v":
                    row["norm_pass_w2v"] = float(bv["best_cer"] <= NORM_PASS_CER)
                row[f"cer_{tag}"] = bv["best_cer"]
                ref = it["spoken"][bv["best_variant"]]
                row[f"wer_{tag}"] = rate(wer(ref, hyp))
            else:
                row[f"cer_{tag}"] = rate(cer(it["text"], hyp))
                row[f"wer_{tag}"] = rate(wer(it["text"], hyp))
                row[f"cer_{tag}_raw"] = rate(cer(it["text"], hyp, norm=False))
            row[f"cer_{tag}_uncapped"] = row[f"cer_{tag}"]
            row[f"cer_{tag}"] = min(CAP, row[f"cer_{tag}"])
            row[f"wer_{tag}"] = min(CAP, row[f"wer_{tag}"])
            if tag == "whisper":
                found, total = english_token_recall(it["text"], hyp)
                if total:
                    row["en_recall_whisper"] = found / total
        if "cer_w2v" in row:
            row["hallucination"] = float(row["cer_w2v_uncapped"] > HALLUCINATION_CER)
        if (system, iid) in sim:
            row["sim"] = sim[(system, iid)]["sim"]
        if (system, iid) in u22:
            row["utmos22"] = u22[(system, iid)]["utmos22"]
        if (system, iid) in u2:
            row["utmosv2"] = u2[(system, iid)]["utmosv2"]
        if (system, iid) in dns:
            row["dnsmos_ovr"] = dns[(system, iid)]["dnsmos_ovr"]
        rows.append(row)
    df = pd.DataFrame(rows)

    # Duration outliers: seconds per normalized reference character vs the median over all
    # synthetic systems; flagged when > 2x or < 0.5x that median.
    from masry_eval.textnorm import normalize

    nchar = {i: max(1, len(normalize(man[i]["text"]))) for i in df["id"].unique()}
    df["sec_per_char"] = df["audio_seconds"] / df["id"].map(nchar)
    med = df.loc[df.system != "ground_truth", "sec_per_char"].median()
    df["duration_outlier"] = np.where(
        df["sec_per_char"].notna(),
        ((df["sec_per_char"] > 2 * med) | (df["sec_per_char"] < 0.5 * med)).astype(float),
        np.nan,
    )
    return df


def main() -> None:
    df = build_rows()
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "per_item.csv", index=False)
    metrics = [m for m in METRICS + ["duration_outlier"] if m in df]

    # "all" pools every item a system has (Habibi-TTS lacks the 6 cropped-reference items,
    # ground truth exists only for Habibi/FLEURS). "common" restricts to items that every
    # synthetic system produced, so its means are directly comparable across systems.
    synth = df[df.system != "ground_truth"]
    n_sys = synth.system.nunique()
    common_ids = set(synth.groupby("id").system.nunique().loc[lambda c: c == n_sys].index)
    groups = {
        "all": df,
        "common": df[df.id.isin(common_ids)],
        "common_clean": df[df.id.isin(common_ids) & df.source.isin(CLEAN_SOURCES)],
    }
    for g, sub in df.groupby("group"):
        groups[g] = sub
    for blk in ("blind_robustness",):
        groups[blk] = df[df.source == blk]

    summ = []
    for gname, sub in groups.items():
        for system, s in sub.groupby("system"):
            for m in metrics:
                x = s[m].to_numpy(dtype=float)
                if np.all(np.isnan(x)):
                    continue
                mean, lo, hi = bootstrap_ci(x, seed=0)
                summ.append(
                    {
                        "group": gname,
                        "system": system,
                        "metric": m,
                        "n": int((~np.isnan(x)).sum()),
                        "mean": mean,
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)

    paired = []
    others = [s for s in df.system.unique() if s not in ("masry", "ground_truth")]
    for gname, sub in groups.items():
        piv = {
            m: sub.pivot_table(index="id", columns="system", values=m, aggfunc="first")
            for m in metrics
            if m in sub and m not in NO_PAIRED
        }
        for other in others:
            for m, p in piv.items():
                if "masry" not in p or other not in p:
                    continue
                both = p[["masry", other]].dropna()
                if len(both) < 5:
                    continue
                t = paired_test(both["masry"], both[other], seed=0)
                paired.append(
                    {
                        "group": gname,
                        "metric": m,
                        "a": "masry",
                        "b": other,
                        "lower_is_better": m in LOWER_IS_BETTER,
                        **t,
                    }
                )
    paired = pd.DataFrame(paired)
    if len(paired):
        # Holm-Bonferroni within each group over the primary metrics x both comparisons.
        fam = paired.metric.isin(HOLM_FAMILY)
        paired["p_holm"] = np.nan
        paired.loc[fam, "p_holm"] = (
            paired[fam].groupby("group")["wilcoxon_p"].transform(holm).to_numpy()
        )
    paired.to_csv(OUT / "paired.csv", index=False)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "n_rows": len(df),
                "systems": sorted(df.system.unique()),
                "hallucination_cer_threshold": HALLUCINATION_CER,
                "norm_pass_cer": NORM_PASS_CER,
                "n_common_items": len(common_ids),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(summ[summ.group == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
