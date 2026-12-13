"""Build the phase-B test set manifests from pinned public data + handwritten sentences.

Deterministic: pinned dataset commits, seeded sampling, sorted outputs. Writes:
    data/testset/manifest.jsonl     one row per synthesis item (committed)
    data/testset/refs.jsonl         reference prompts for cloning (committed, metadata only)
    data/refs/*.wav                 reference audio extracted from the datasets (gitignored)

Usage:
    uv run python scripts/build_testset.py --config configs/testset.yaml
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import yaml
from huggingface_hub import hf_hub_download


def _load_parquet(repo: str, revision: str, filename: str):
    path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    return pq.read_table(path)


def _decode(audio_cell) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio_cell["bytes"]), always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32), sr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/testset.yaml")
    with open(ap.parse_args().config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    rng = random.Random(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    refs_dir = Path(cfg["refs_audio_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    refs: list[dict] = []

    # --- Habibi EGY (MGB-3-derived Egyptian test set) ---------------------------------
    h = cfg["habibi"]
    tbl = _load_parquet(h["repo"], h["revision"], h["file"])
    meta = tbl.select(["text", "duration", "speaker_id"]).to_pylist()
    eligible = [i for i, r in enumerate(meta) if h["min_s"] <= r["duration"] <= h["max_s"]]
    chosen = sorted(rng.sample(eligible, h["n_items"]))
    for i in chosen:
        r = meta[i]
        items.append(
            {
                "id": f"hab{i:04d}",
                "source": "habibi_egy",
                "row": i,
                "text": r["text"],
                "gt_duration": r["duration"],
                "speaker_id": r["speaker_id"],
                "has_gt_audio": True,
            }
        )
    # reference prompts: distinct speakers not used as targets, 3-10 s
    used_spk = {meta[i]["speaker_id"] for i in chosen}
    pool = [
        i
        for i, r in enumerate(meta)
        if h["ref_min_s"] <= r["duration"] <= h["ref_max_s"] and i not in set(chosen)
    ]
    rng.shuffle(pool)
    seen: set[int] = set()
    audio_col = tbl.column("audio")
    for i in pool:
        spk = meta[i]["speaker_id"]
        if spk in seen or (h.get("ref_disjoint_speakers") and spk in used_spk):
            continue
        seen.add(spk)
        wav, sr = _decode(audio_col[i].as_py())
        rid = f"ref_hab{i:04d}"
        sf.write(refs_dir / f"{rid}.wav", wav, sr)
        refs.append(
            {
                "id": rid,
                "source": "habibi_egy",
                "row": i,
                "speaker_id": spk,
                "text": meta[i]["text"],
                "duration": meta[i]["duration"],
                "sr": sr,
                "path": str(refs_dir / f"{rid}.wav"),
                "gender": None,
            }
        )
        if len(refs) >= h["n_refs"]:
            break
    del tbl, audio_col

    # --- FLEURS ar_eg (read MSA by Egyptian speakers; intelligibility reference) -------
    f = cfg["fleurs"]
    tbl = _load_parquet(f["repo"], f["revision"], f["file"])
    meta = tbl.select(["id", "raw_transcription", "gender", "num_samples"]).to_pylist()
    # FLEURS repeats sentences across speakers: one row per unique sentence id
    first_row: dict[int, int] = {}
    for i, r in enumerate(meta):
        first_row.setdefault(r["id"], i)
    rows = sorted(rng.sample(sorted(first_row.values()), f["n_items"]))
    for i in rows:
        r = meta[i]
        items.append(
            {
                "id": f"flr{r['id']:05d}",
                "source": "fleurs_ar_eg",
                "row": i,
                "text": r["raw_transcription"],
                "gt_duration": r["num_samples"] / 16000,
                "gender": r["gender"],
                "has_gt_audio": True,
            }
        )
    del tbl

    # --- handwritten blocks --------------------------------------------------------------
    # Blind set written by an independent agent (see docs/methodology.md); used verbatim.
    with open(cfg["handwritten"], encoding="utf-8") as fh:
        hw = yaml.safe_load(fh)
    by_id: dict[str, dict] = {}
    for block in ("codeswitch", "normalization", "robustness"):
        for x in hw[block]:
            row = {"id": x["id"], "source": f"blind_{block}"}
            row.update({k: v for k, v in x.items() if k != "id"})
            items.append(row)
            by_id[x["id"]] = row

    # Harness-owned cloning stress conditions applied on top of blind texts.
    for c in cfg.get("clone_conditions", []):
        base = by_id[c["text_id"]]
        items.append(
            {
                "id": f"{c['text_id']}__{c['condition']}",
                "source": "clone_condition",
                "text": base["text"],
                "text_id": c["text_id"],
                "condition": c["condition"],
                **{k: v for k, v in c.items() if k not in ("text_id", "condition")},
            }
        )

    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out_dir / "refs.jsonl", "w", encoding="utf-8") as fh:
        for r in refs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_src: dict[str, int] = {}
    for it in items:
        by_src[it["source"]] = by_src.get(it["source"], 0) + 1
    print(
        json.dumps(
            {
                "items": len(items),
                "by_source": by_src,
                "refs": len(refs),
                "ref_durations": [round(r["duration"], 1) for r in refs],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
