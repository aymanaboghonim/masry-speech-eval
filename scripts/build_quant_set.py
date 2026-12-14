"""Build the job list for the quantization comparison (CPU only, deterministic).

Sets (same texts, references and seeds as the main evaluation):
  daily       test set v2 everyday Egyptian (50)
  clean       v1 blind robustness (30, v2 proofread text where it was fixed) + v1 Habibi EGY
              items not flagged by scripts/flag_text_quality.py (55)  -> 85
  codeswitch  v1 blind code-switch (40)

v1 jobs are read back from the Masry generation records (results/gen/masry/<id>.json), so the
reference and seed of every item are exactly the ones used in the main run.

    uv run python scripts/build_quant_set.py   # -> data/testset/quant/{jobs,manifest}.jsonl
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from masry_eval.jobs import read_jsonl

JOB_KEYS = ("id", "source", "text", "ref_id", "ref_path", "ref_text", "seed", "condition")
OUT = Path("data/testset/quant")


def main() -> None:
    flagged = {
        r["id"]: r["flagged"] == "True"
        for r in csv.DictReader(open("results/text_quality_flags.csv", encoding="utf-8"))
    }
    v1_man = {it["id"]: it for it in read_jsonl("data/testset/manifest.jsonl")}
    v2_jobs = {j["id"]: j for j in read_jsonl("data/testset/v2/jobs.jsonl")}
    v2_man = {it["id"]: it for it in read_jsonl("data/testset/v2/manifest.jsonl")}

    jobs, man = [], []
    for iid, j in v2_jobs.items():
        if j["source"] == "egy_daily":
            jobs.append({**j, "subset": "daily"})
            man.append(v2_man[iid])
    for iid, it in v1_man.items():
        src = it["source"]
        if src == "blind_robustness" or (src == "habibi_egy" and not flagged.get(iid, True)):
            subset = "clean"
        elif src == "blind_codeswitch":
            subset = "codeswitch"
        else:
            continue
        if iid in v2_jobs:  # proofread fix from test set v2
            jobs.append({**v2_jobs[iid], "subset": subset})
            man.append({**it, **v2_man[iid]})
            continue
        rec = json.loads(Path(f"results/gen/masry/{iid}.json").read_text("utf-8"))
        jobs.append({**{k: rec.get(k) for k in JOB_KEYS}, "subset": subset})
        man.append(it)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "jobs.jsonl", "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as f:
        for it in man:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["subset"]] = counts.get(j["subset"], 0) + 1
    print(counts, len(jobs))


if __name__ == "__main__":
    main()
