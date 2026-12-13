"""Score generated audio with one scoring model at a time (runs in .venv-eval).

    python scripts/score.py asr_w2v_egy      # Egyptian wav2vec2 CTC (primary ASR)
    python scripts/score.py asr_whisper      # whisper-large-v3-turbo (second opinion, Latin)
    python scripts/score.py sim              # speaker similarity to the reference prompt
    python scripts/score.py utmos22          # UTMOS22 strong (as in the Habibi-TTS paper)
    python scripts/score.py utmosv2
    python scripts/score.py dnsmos           # DNSMOS P.835 (SIG/BAK/OVRL) + P.808, CPU

Inputs: results/gen/<system>/<id>.wav (+ <id>.json with status ok), and data/gt/<id>.wav as
system "ground_truth". Output: results/scores/<scorer>/<system>.jsonl, one line per item;
items already scored are skipped, so every scorer is resumable.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

log = logging.getLogger("score")
# GEN_DIR / SCORES_DIR / GT_DIR let the same scorers run on a separate set (test set v2).
GEN = Path(os.environ.get("GEN_DIR", "results/gen"))
GT = Path(os.environ.get("GT_DIR", "data/gt"))
OUT = Path(os.environ.get("SCORES_DIR", "results/scores"))
REFS = Path("data/testset/refs.jsonl")
DEV = os.environ.get("SCORE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# Pinned scoring models (revision = commit sha where it applies; see docs/methodology.md).
W2V_EGY = "IbrahimAmin/egyptian-arabic-wav2vec2-xlsr-53"
W2V_EGY_REV = "c2ce8d4d8d548a21c6ea88d5506cb3cf4508a654"
WHISPER = "openai/whisper-large-v3-turbo"
WHISPER_REV = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
SV_FALLBACK = "microsoft/wavlm-base-plus-sv"
SV_FALLBACK_REV = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
SIM_CKPT_SHA256 = "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
# SIM checkpoint (Seed-TTS-eval WavLM-large ECAPA; unofficial HF mirror, sha256 of the LFS
# object 51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b), loaded with
# torch.load(weights_only=True): Dongchao/UniAudio@835f07dcf1bdf586b0f427be59e4d48d0320f00e


def items(systems=None):
    """Yield (system, id, wav_path, record)."""
    for sysdir in sorted(GEN.iterdir()) if GEN.exists() else []:
        if not sysdir.is_dir() or (systems and sysdir.name not in systems):
            continue
        for js in sorted(sysdir.glob("*.json")):
            if js.name.startswith("_"):
                continue
            rec = json.loads(js.read_text(encoding="utf-8"))
            if rec.get("status") == "ok" and (sysdir / f"{js.stem}.wav").exists():
                yield sysdir.name, js.stem, sysdir / f"{js.stem}.wav", rec
    if GT.exists() and (not systems or "ground_truth" in systems):
        for w in sorted(GT.glob("*.wav")):
            yield "ground_truth", w.stem, w, {}


def load16k(path) -> np.ndarray:
    import librosa

    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav


class Sink:
    """Append-only jsonl per (scorer, system); remembers what is already done."""

    def __init__(self, scorer: str):
        self.dir = OUT / scorer
        self.dir.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, set[str]] = {}

    def has(self, system: str, item: str) -> bool:
        if system not in self.done:
            p = self.dir / f"{system}.jsonl"
            self.done[system] = (
                {json.loads(x)["id"] for x in p.read_text(encoding="utf-8").splitlines() if x}
                if p.exists()
                else set()
            )
        return item in self.done[system]

    def put(self, system: str, item: str, **values) -> None:
        with open(self.dir / f"{system}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": item, **values}, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.done[system].add(item)


def todo(sink: Sink, systems=None):
    return [x for x in items(systems) if not sink.has(x[0], x[1])]


# --- scorers -------------------------------------------------------------------------------


def asr_w2v_egy(sink: Sink, jobs):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(W2V_EGY, revision=W2V_EGY_REV)
    model = Wav2Vec2ForCTC.from_pretrained(W2V_EGY, revision=W2V_EGY_REV).to(DEV).eval()
    seg = 20 * 16000  # long-form: decode 20 s windows independently and join
    for system, item, path, _ in jobs:
        wav = load16k(path)
        texts = []
        for s in range(0, max(len(wav), 1), seg):
            chunk = wav[s : s + seg]
            if len(chunk) < 1600:
                continue
            inp = proc(chunk, sampling_rate=16000, return_tensors="pt").input_values.to(DEV)
            with torch.inference_mode():
                ids = model(inp).logits.argmax(-1)[0]
            texts.append(proc.decode(ids))
        sink.put(system, item, hyp=" ".join(texts).strip(), model=W2V_EGY)


def asr_whisper(sink: Sink, jobs):
    from transformers import pipeline

    pipe = pipeline(
        "automatic-speech-recognition",
        model=WHISPER,
        revision=WHISPER_REV,
        torch_dtype=torch.float16,
        device=DEV,
        chunk_length_s=30,
    )
    for system, item, path, _ in jobs:
        out = pipe(
            load16k(path),
            generate_kwargs={"language": "arabic", "task": "transcribe", "num_beams": 1},
        )
        sink.put(system, item, hyp=out["text"].strip(), model=WHISPER)


def _refs():
    return {r["id"]: r for r in map(json.loads, REFS.read_text(encoding="utf-8").splitlines())}


def sim(sink: Sink, jobs):
    """Cosine similarity between speaker embeddings of the output and the ORIGINAL
    (unmodified) reference prompt. Uses the Seed-TTS-eval WavLM-large ECAPA-TDNN when its
    checkpoint is available (SIM_CKPT env var), else microsoft/wavlm-base-plus-sv."""
    refs = _refs()
    ckpt = os.environ.get("SIM_CKPT")
    if not ckpt and os.environ.get("SIM_ALLOW_FALLBACK") != "1":
        raise SystemExit("SIM_CKPT is not set; set SIM_ALLOW_FALLBACK=1 to use " + SV_FALLBACK)
    if ckpt:
        import hashlib

        h = hashlib.sha256()
        with open(ckpt, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != SIM_CKPT_SHA256:
            raise SystemExit(f"SIM checkpoint sha256 mismatch: {h.hexdigest()}")
        # f5_tts's ECAPA wrapper fetches WavLM-large via torch.hub("s3prl/s3prl") from an
        # unpinned GitHub branch. Route it to the pip-pinned s3prl instead (same entry point),
        # importing only the WavLM upstream (s3prl.hub imports modules that need removed
        # torchaudio APIs).
        import torchaudio

        if not hasattr(torchaudio, "set_audio_backend"):
            torchaudio.set_audio_backend = lambda *a, **k: None
        from s3prl.upstream.wavlm import hubconf as s3prl_wavlm

        _hub_load = torch.hub.load
        torch.hub.load = lambda repo, name, *a, **k: (
            getattr(s3prl_wavlm, name)()
            if repo == "s3prl/s3prl"
            else _hub_load(repo, name, *a, **k)
        )
        from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL

        model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        if missing:
            raise RuntimeError(f"SIM checkpoint missing keys: {missing[:5]}")
        model = model.to(DEV).eval()
        name = "wavlm_large_ecapa(seed-tts-eval)"

        def embed(w):
            with torch.inference_mode():
                return model(torch.from_numpy(w)[None].to(DEV)).float()
    else:
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

        fe = Wav2Vec2FeatureExtractor.from_pretrained(SV_FALLBACK, revision=SV_FALLBACK_REV)
        model = WavLMForXVector.from_pretrained(SV_FALLBACK, revision=SV_FALLBACK_REV)
        model = model.to(DEV).eval()
        name = SV_FALLBACK

        def embed(w):
            x = fe(w, sampling_rate=16000, return_tensors="pt").to(DEV)
            with torch.inference_mode():
                return model(**x).embeddings.float()

    cache: dict[str, torch.Tensor] = {}
    for system, item, path, rec in jobs:
        if system == "ground_truth" or not rec.get("ref_id"):
            continue
        rid = rec["ref_id"]
        if rid not in cache:
            cache[rid] = embed(load16k(refs[rid]["path"]))
        e = embed(load16k(path))
        s = torch.nn.functional.cosine_similarity(e, cache[rid]).item()
        sink.put(system, item, sim=s, ref_id=rid, model=name)


def utmos22(sink: Sink, jobs):
    predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    predictor = predictor.to(DEV).eval()
    for system, item, path, _ in jobs:
        w = torch.from_numpy(load16k(path))[None].to(DEV)
        with torch.inference_mode():
            s = predictor(w, 16000).item()
        sink.put(system, item, utmos22=s)


def utmosv2(sink: Sink, jobs):
    import utmosv2 as u

    model = u.create_model(pretrained=True, device=DEV)
    for system, item, path, _ in jobs:
        s = model.predict(input_path=str(path), device=DEV, num_workers=0, verbose=False)
        sink.put(system, item, utmosv2=float(s))


def dnsmos(sink: Sink, jobs):
    from torchmetrics.functional.audio.dnsmos import (
        deep_noise_suppression_mean_opinion_score as f,
    )

    for system, item, path, _ in jobs:
        w = torch.from_numpy(load16k(path))
        p808, sig, bak, ovr = f(w, fs=16000, personalized=False, device="cpu").tolist()
        sink.put(system, item, dnsmos_p808=p808, dnsmos_sig=sig, dnsmos_bak=bak, dnsmos_ovr=ovr)


SCORERS = {f.__name__: f for f in (asr_w2v_egy, asr_whisper, sim, utmos22, utmosv2, dnsmos)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scorer", choices=list(SCORERS))
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--limit", type=int, help="score only the first N pending items (smoke test)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(0)
    sink = Sink(args.scorer)
    jobs = todo(sink, args.systems)[: args.limit]
    log.info("%s: %d items to score", args.scorer, len(jobs))
    if jobs:
        SCORERS[args.scorer](sink, jobs)
    log.info("%s: done", args.scorer)


if __name__ == "__main__":
    main()
