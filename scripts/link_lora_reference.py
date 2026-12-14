"""Link the unmerged-LoRA outputs (main runs) for the quant set into results/gen_quant/masry_lora,
so they are scored exactly like the merged/quantized systems (same seeds/refs/text required)."""

import json
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
out = Path("results/gen_quant/masry_lora")
out.mkdir(parents=True, exist_ok=True)
n = skip = 0
for line in Path("data/testset/quant/jobs.jsonl").read_text(encoding="utf-8").splitlines():
    j = json.loads(line)
    for src in (Path("results/gen_v2/masry"), Path("results/gen/masry")):
        js, wav = src / f"{j['id']}.json", src / f"{j['id']}.wav"
        if js.exists() and wav.exists():
            rec = json.loads(js.read_text("utf-8"))
            if (
                rec.get("text") == j["text"]
                and rec.get("seed") == j["seed"]
                and rec.get("ref_path") == j["ref_path"]
                and rec.get("status") == "ok"
            ):
                rec["system"] = "masry_lora"
                dst = out / wav.name
                if not dst.exists():
                    os.symlink(os.path.abspath(wav), dst)
                (out / js.name).write_text(json.dumps(rec, ensure_ascii=False), "utf-8")
                n += 1
                break
    else:
        skip += 1
        print("no matching LoRA output:", j["id"])
print("linked", n, "skipped", skip)
