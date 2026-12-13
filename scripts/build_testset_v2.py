"""Build test set v2: clean everyday Egyptian sentences plus proofread fixes (CPU only).

    uv run python scripts/build_testset_v2.py --review data/testset/review_v2_auto.json

Inputs:
- data/testset/egy_daily_v1.yaml (50 everyday sentences);
- the review file: a context-free LLM proofreader's ok/fix/drop per text, applied as-is.

Outputs in data/testset/v2/:
- manifest.jsonl: daily items (source "egy_daily") plus blind items whose text was fixed;
- jobs.jsonl: one job per item, with the same configs/eval.yaml seed scheme. Fixed blind
  items keep their original reference speaker and seed, so only the text differs from v1.
  Daily items continue the v1 reference rotation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from masry_eval.jobs import item_seed, plan_jobs, read_jsonl

OUT = Path("data/testset/v2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default="data/testset/review_v2_auto.json")
    ap.add_argument("--config", default="configs/eval.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    review = {r["id"]: r for r in json.loads(Path(a.review).read_text(encoding="utf-8"))}
    v1 = read_jsonl(cfg["manifest"])
    refs = read_jsonl(cfg["refs"])
    daily = yaml.safe_load(Path("data/testset/egy_daily_v1.yaml").read_text(encoding="utf-8"))

    items = []
    for d in daily["items"]:
        r = review.get(d["id"], {"verdict": "ok"})
        if r["verdict"] == "drop":
            continue
        text = r["text"] if r["verdict"] == "fix" else d["text"]
        items.append(
            {
                "id": d["id"],
                "source": "egy_daily",
                "text": text,
                "review": r["verdict"],
                "original_text": d["text"],
            }
        )
    fixed = []
    for it in v1:
        r = review.get(it["id"])
        if r and r["verdict"] == "fix":
            new = dict(it, text=r["text"], review="fix", original_text=it["text"])
            if "spoken" in it:  # keep spoken variants consistent with the edited text
                new["spoken"] = [
                    s.replace(it["text"], r["text"]) if it["text"] in s else s for s in it["spoken"]
                ]
            fixed.append(new)

    # Daily items continue the v1 reference rotation; fixed items reuse their v1 job.
    v1_jobs = {j.id: j for j in plan_jobs(v1, refs, cfg["seed"], Path(cfg["derived_refs_dir"]))}
    plain = [it for it in v1 if it["source"] != "clone_condition"]
    jobs = []
    for k, it in enumerate(items):
        ref = refs[(len(plain) + k) % len(refs)]
        jobs.append(
            {
                "id": it["id"],
                "source": it["source"],
                "text": it["text"],
                "ref_id": ref["id"],
                "ref_path": ref["path"],
                "ref_text": ref["text"],
                "seed": item_seed(cfg["seed"], it["id"]),
                "condition": None,
            }
        )
    for it in fixed:
        j = v1_jobs[it["id"]].to_dict()
        j["text"] = it["text"]
        jobs.append(j)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("manifest.jsonl", items + fixed), ("jobs.jsonl", jobs)):
        with (OUT / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"v2: {len(items)} daily + {len(fixed)} fixed blind items -> {len(jobs)} jobs")


if __name__ == "__main__":
    main()
