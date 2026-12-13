"""Generation job planning and resumable, atomic per-utterance outputs.

Everything here is CPU-only and deterministic so it can be unit-tested without a GPU.

Protocol (see docs/methodology.md):
- every item is synthesized in cloning mode from one of the 10 Habibi reference prompts;
- the default reference of item ``k`` (manifest order, clone-condition rows excluded) is
  ``refs[k % len(refs)]`` - a balanced, order-stable assignment;
- clone-condition rows reuse the reference of the blind-set text they point to, then derive
  a modified reference (crop / additive noise / opposite-gender reference);
- each item gets its own seed derived from (global seed, item id), so results do not depend
  on run order and a resumed run reproduces the same seeds.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class Job:
    id: str
    source: str
    text: str
    ref_id: str
    ref_path: str  # path actually given to the model (derived file for conditions)
    ref_text: str  # transcript of the *original* reference (needed by Habibi-TTS)
    seed: int
    condition: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def item_seed(global_seed: int, item_id: str) -> int:
    h = hashlib.sha256(f"{global_seed}:{item_id}".encode()).digest()
    return int.from_bytes(h[:4], "big") & 0x7FFFFFFF


def _opposite_gender_ref(refs: list[dict], ref: dict, key: str) -> dict:
    g = ref.get("gender")
    if g not in ("male", "female"):
        raise ValueError(f"reference {ref['id']} has no gender label; run label_ref_gender.py")
    cands = [r for r in refs if r.get("gender") not in (None, g)]
    if not cands:
        raise ValueError(f"no reference of the opposite gender to {ref['id']} ({g})")
    # deterministic choice among candidates
    i = int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(cands)
    return cands[i]


def derive_reference(src: str | Path, dst: str | Path, *, seconds=None, snr_db=None, seed=0):
    """Write a modified copy of a reference wav (crop and/or white noise at ``snr_db``)."""
    wav, sr = sf.read(str(src), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if seconds is not None:
        wav = wav[: int(round(seconds * sr))]
    if snr_db is not None:
        rng = np.random.default_rng(seed)
        p_sig = float(np.mean(wav**2))
        noise = rng.standard_normal(len(wav)).astype(np.float32)
        noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)) / float(np.mean(noise**2)))
        wav = wav + noise
        peak = float(np.max(np.abs(wav)))
        if peak > 0.999:  # avoid clipping; scaling keeps the SNR unchanged
            wav = wav * (0.999 / peak)
    atomic_write_wav(dst, wav, sr)
    return len(wav) / sr


def plan_jobs(manifest: list[dict], refs: list[dict], global_seed: int, derived_dir: Path):
    """Return the ordered job list. Writes derived reference wavs into ``derived_dir``."""
    if not refs:
        raise ValueError("no references")
    by_id = {r["id"]: r for r in refs}
    default_ref: dict[str, dict] = {}
    k = 0
    for it in manifest:
        if it["source"] != "clone_condition":
            default_ref[it["id"]] = refs[k % len(refs)]
            k += 1

    jobs: list[Job] = []
    for it in manifest:
        seed = item_seed(global_seed, it["id"])
        cond = it.get("condition")
        if cond is None:
            ref = default_ref[it["id"]]
            jobs.append(
                Job(it["id"], it["source"], it["text"], ref["id"], ref["path"], ref["text"], seed)
            )
            continue
        base_ref = default_ref[it["text_id"]]
        ref = base_ref
        if it.get("cross_gender"):
            ref = _opposite_gender_ref(refs, base_ref, it["id"])
        path = ref["path"]
        if it.get("ref_seconds") is not None or it.get("snr_db") is not None:
            path = str(derived_dir / f"{it['id']}.wav")
            derive_reference(
                ref["path"], path, seconds=it.get("ref_seconds"), snr_db=it.get("snr_db"), seed=seed
            )
        jobs.append(
            Job(it["id"], it["source"], it["text"], ref["id"], path, ref["text"], seed, cond)
        )
    assert all(j.ref_id in by_id for j in jobs)
    return jobs


# --- atomic, resumable outputs ---------------------------------------------------------


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: str | Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def atomic_write_wav(path: str | Path, wav: np.ndarray, sr: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".wav")
    os.close(fd)
    try:
        sf.write(tmp, np.asarray(wav, dtype=np.float32), sr, subtype="PCM_16")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def is_done(out_dir: Path, item_id: str) -> bool:
    """An item is done when its record says ok and its wav exists (record written last)."""
    rec = out_dir / f"{item_id}.json"
    if not rec.exists():
        return False
    try:
        r = json.loads(rec.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return r.get("status") == "ok" and (out_dir / f"{item_id}.wav").exists()
