"""Tables for the merged / quantized Masry checkpoints (CPU only).

Reads
  results/quant/per_item.csv          scripts/aggregate.py on results/gen_quant (AGG_* env)
  results/gen_quant/<system>/*.json   per-item RTF; _run.json for memory / load / TTFA
  artifacts/smoke/<system>/           smoke runs (3-5 items) and their scores
  artifacts/merged/masry-bf16/merge_report.json
Writes
  results/quant/report.json and docs/results_quant_tables.md (generated; the narrative lives
  in docs/results_quant.md).

Paired tests: each quantized system vs the merged bf16 checkpoint, per item, two-sided
Wilcoxon signed-rank on the pooled set; Holm over all (system x metric) tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import wilcoxon

from masry_eval.jobs import read_jsonl
from masry_eval.metrics import bootstrap_ci

METRICS = ["cer_w2v", "cer_whisper", "sim", "utmos22", "dnsmos_ovr"]
REF = "masry_merged_bf16"
SUBSETS = ["daily", "clean", "codeswitch"]
OUT = Path("results/quant")


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def load_json(p: Path) -> dict:
    return json.loads(p.read_text("utf-8")) if p.exists() else {}


def wav_parity(a_dir: Path, b_dir: Path) -> list[dict]:
    rows = []
    for w in sorted(a_dir.glob("*.wav")):
        if not (b_dir / w.name).exists():
            continue
        x, _ = sf.read(w)
        y, _ = sf.read(b_dir / w.name)
        r = {
            "id": w.stem,
            "seconds_a": len(x) / 48000,
            "seconds_b": len(y) / 48000,
            "identical": bool(len(x) == len(y) and np.array_equal(x, y)),
        }
        if len(x) == len(y):
            r["max_abs_diff"] = float(np.abs(x - y).max())
        rows.append(r)
    return rows


def perf(sys_dir: Path) -> dict:
    recs = [load_json(p) for p in sys_dir.glob("*.json") if not p.name.startswith("_")]
    recs = [r for r in recs if r.get("status") == "ok"]
    run = load_json(sys_dir / "_run.json")
    return {
        "items_ok": len(recs),
        "rtf_mean": float(np.mean([r["rtf"] for r in recs])) if recs else None,
        "rtf_median": float(np.median([r["rtf"] for r in recs])) if recs else None,
        "load_seconds": run.get("load_seconds"),
        "quantize_seconds": run.get("quantize_seconds"),
        "weights_mib": run.get("weights_mib_after_quant"),
        "peak_torch_allocated_mib": run.get("peak", {}).get("torch_max_allocated_mib"),
        "peak_torch_reserved_mib": run.get("peak", {}).get("torch_max_reserved_mib"),
        "device_used_mib_end": run.get("peak", {}).get("device_used_mib"),
        "peak_host_rss_mib": run.get("peak_host_rss_mib"),
        "ttfa_seconds": run.get("streaming", {}).get("ttfa_seconds"),
        "saved_state_dict_bytes": run.get("saved_state_dict_bytes"),
        "quantization": run.get("quantization"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep: dict = {"merge": load_json(Path("artifacts/merged/masry-bf16/merge_report.json"))}
    rep["merge"].pop("lora_config", None)

    # parity of the merged bf16 checkpoint with the LoRA runtime (same seeds and references)
    gen_v2 = Path("results/gen_v2/masry")
    rep["parity"] = {
        "lora_rerun_vs_main_run": wav_parity(Path("artifacts/merged/parity/lora_unmerged"), gen_v2),
        "merged_bf16_vs_main_run": wav_parity(Path("artifacts/smoke/masry_merged_bf16"), gen_v2),
    }
    rep["smoke"] = {d.name: perf(d) for d in sorted(Path("artifacts/smoke").glob("masry_*"))}
    sp = Path("artifacts/smoke_agg/per_item.csv")
    if sp.exists():
        sdf = pd.read_csv(sp)
        for s, g in sdf.groupby("system"):
            if s in rep["smoke"]:
                rep["smoke"][s] |= {f"{m}_mean": float(g[m].mean()) for m in METRICS if m in g}

    jobs = {j["id"]: j["subset"] for j in read_jsonl("data/testset/quant/jobs.jsonl")}
    pi = OUT / "per_item.csv"
    if pi.exists():
        df = pd.read_csv(pi)
        df["subset"] = df["id"].map(jobs)
        df = df[df.subset.notna()]
        systems = sorted(df.system.unique())
        rep["perf"] = {s: perf(Path("results/gen_quant") / s) for s in systems}
        means = []
        for s in systems:
            for sub in SUBSETS + ["all"]:
                d = df[(df.system == s) & ((df.subset == sub) | (sub == "all"))]
                row = {"system": s, "subset": sub, "n": len(d)}
                for m in METRICS:
                    x = d[m].dropna().to_numpy()
                    _, lo, hi = bootstrap_ci(x) if len(x) > 1 else (0, np.nan, np.nan)
                    row |= {m: float(x.mean()) if len(x) else None, f"{m}_ci": [lo, hi]}
                means.append(row)
        rep["means"] = means
        tests = []
        ref = df[df.system == REF].set_index("id")
        for s in systems:
            if s == REF:
                continue
            d = df[df.system == s].set_index("id")
            for m in METRICS:
                both = d[[m]].join(ref[[m]], rsuffix="_ref").dropna()
                diff = both[m] - both[f"{m}_ref"]
                p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
                tests.append(
                    {
                        "system": s,
                        "metric": m,
                        "n": len(diff),
                        "mean_diff": float(diff.mean()),
                        "p": p,
                    }
                )
        for t, ph in zip(tests, holm([t["p"] for t in tests]), strict=True):
            t["p_holm"] = ph
        rep["paired_vs_bf16"] = tests
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str), "utf-8")
    write_md(rep)


def f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_md(rep: dict) -> None:
    L = [
        "# Merged / quantized Masry: generated tables",
        "",
        "Generated by `scripts/quant_report.py` from `results/quant/report.json`.",
        "",
    ]
    m = rep.get("merge", {})
    if m:
        L += [
            "## Merge",
            "",
            f"- merged layers: {m.get('merged_layers')}, scaling "
            f"{m.get('scaling')}, model.safetensors sha256 `{m.get('model_safetensors_sha256')}`",
            f"- worst per-layer error (random bf16 inputs): {m.get('layer_check_worst')}",
            "",
        ]
    for k, rows in rep.get("parity", {}).items():
        if rows:
            L += [
                f"### Parity: {k}",
                "",
                "| id | seconds a | seconds b | identical | max abs diff |",
                "|---|---|---|---|---|",
            ]
            L += [
                f"| {r['id']} | {r['seconds_a']:.2f} | {r['seconds_b']:.2f} | {r['identical']} "
                f"| {f(r.get('max_abs_diff'), 4)} |"
                for r in rows
            ]
            L.append("")

    def perf_table(title, d):
        out = [
            f"## {title}",
            "",
            "| system | items | RTF mean | weights MiB | peak alloc MiB | "
            "peak reserved MiB | host RSS MiB | TTFA s | load s | saved MB |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for s, p in d.items():
            sb = p.get("saved_state_dict_bytes")
            out.append(
                f"| {s} | {p['items_ok']} | {f(p['rtf_mean'], 2)} | {f(p['weights_mib'], 0)} "
                f"| {f(p['peak_torch_allocated_mib'], 0)} | {f(p['peak_torch_reserved_mib'], 0)} "
                f"| {f(p['peak_host_rss_mib'], 0)} | {f(p['ttfa_seconds'], 2)} "
                f"| {f(p['load_seconds'], 1)} | {f(sb / 1e6 if sb else None, 0)} |"
                + (
                    f" CER w2v {f(p.get('cer_w2v_mean'))}, whisper {f(p.get('cer_whisper_mean'))}"
                    if "cer_w2v_mean" in p
                    else ""
                )
            )
        return out + [""]

    if rep.get("smoke"):
        L += perf_table("Smoke runs", rep["smoke"])
    if rep.get("perf"):
        L += perf_table("Full runs: performance", rep["perf"])
    if rep.get("means"):
        L += [
            "## Full runs: quality (mean [95% CI])",
            "",
            "| system | subset | n | " + " | ".join(METRICS) + " |",
            "|---|---|---|" + "---|" * len(METRICS),
        ]
        for r in rep["means"]:
            cells = [f"{f(r[mm])} [{f(r[mm + '_ci'][0])}, {f(r[mm + '_ci'][1])}]" for mm in METRICS]
            L.append(f"| {r['system']} | {r['subset']} | {r['n']} | " + " | ".join(cells) + " |")
        L += [
            "",
            "## Paired vs merged bf16 (all items, Wilcoxon, Holm)",
            "",
            "| system | metric | n | mean diff | p | p (Holm) |",
            "|---|---|---|---|---|---|",
        ]
        L += [
            f"| {t['system']} | {t['metric']} | {t['n']} | {t['mean_diff']:+.4f} | {t['p']:.3g} "
            f"| {t['p_holm']:.3g} |"
            for t in rep.get("paired_vs_bf16", [])
        ]
    Path("docs/results_quant_tables.md").write_text("\n".join(L) + "\n", "utf-8")


if __name__ == "__main__":
    main()
