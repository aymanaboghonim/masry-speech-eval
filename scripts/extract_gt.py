"""Write the ground-truth recordings of the Habibi and FLEURS test items to data/gt/<id>.wav.

Used as the "ground truth" row (ASR error floor, MOS of real speech). CPU only; reads the
pinned parquet files from the HF cache (configs/testset.yaml).

    uv run python scripts/extract_gt.py
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import yaml
from huggingface_hub import hf_hub_download

from masry_eval.jobs import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/testset.yaml")
    ap.add_argument("--manifest", default="data/testset/manifest.jsonl")
    ap.add_argument("--out", default="data/gt")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = read_jsonl(args.manifest)
    for key, source in (("habibi", "habibi_egy"), ("fleurs", "fleurs_ar_eg")):
        rows = {it["row"]: it["id"] for it in items if it["source"] == source}
        c = cfg[key]
        path = hf_hub_download(c["repo"], c["file"], revision=c["revision"], repo_type="dataset")
        pf = pq.ParquetFile(path)
        offset = 0
        for batch in pf.iter_batches(batch_size=64, columns=["audio"]):
            col = batch.column("audio").to_pylist()
            for j, a in enumerate(col):
                i = offset + j
                if i in rows and not (out / f"{rows[i]}.wav").exists():
                    wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                    sf.write(out / f"{rows[i]}.wav", wav, sr)
            offset += len(col)
        print(source, len(rows))


if __name__ == "__main__":
    main()
