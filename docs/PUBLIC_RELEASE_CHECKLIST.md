# Public release checklist

Status on 2026-12-14: the repository is **private**. This file lists what to check or change
before making it public. It was written from a scan of `git ls-files`, the full git history,
and the model/dataset cards (fetched 2026-12-14). Items marked *unverified* still need a check.

## What the repository contains

- Code (`src/`, `scripts/`, `tests/`, `envs/`), configs, docs.
- Test-set **text** and metadata (`data/testset/*.jsonl|yaml`, `listening_test/plan.json`),
  per-item scores with ASR transcripts (`results/**/*.csv|jsonl`), summaries and reports.
- **No audio, no model weights, no tokens, no listening answers** (checked: no `.wav/.m4a/.pt/
  .pth/.safetensors` in any commit; no secrets matched in the working tree or history;
  `listening_portable/answers*/`, `results/listening*/*.jsonl`, `data/testset/review_v2.json`
  and own-voice data were never committed).

## Third-party text in the repo

| Source | Where | License | Action |
|---|---|---|---|
| FLEURS ar_eg (40 items) | `data/testset/manifest.jsonl`, `results/per_item.csv`, scores | CC-BY-4.0 | Keep; add attribution in README (done below) |
| Habibi EGY subset of `SWivid/Habibi` (100 items + 10 reference transcripts) | `data/testset/manifest.jsonl`, `refs.jsonl`, `results/*` | Dataset card: Apache-2.0 for all subsets except SAU | Keep; attribute. Original source of the EGY recordings is *unverified* (card does not say) |
| Blind code-switch / normalization / robustness sets | `data/testset/handwritten.yaml`, manifest | Written for this project | Ours (Apache-2.0 with the code) |
| `egy_daily` everyday sentences | `data/testset/egy_daily_v1.yaml`, `v2/` | Written for this project | Ours |
| MGB-3 | **not in the repo** (only a training source of the Egyptian wav2vec2 ASR we use) | research terms, *unverified* | Nothing to remove |

## Models used (not redistributed; referenced by id + revision)

| Model | License | Notes |
|---|---|---|
| openbmb/VoxCPM2 | Apache-2.0 | Card forbids impersonation/fraud/disinformation and asks that AI audio be labeled |
| MLOpsMENA/Masry-Speech (LoRA) | Apache-2.0 | Gated (accept terms on HF); "use responsibly". The merged/quantized checkpoints we built are derivatives: **do not upload them** without MLOpsMENA's agreement |
| SWivid/Habibi-TTS | EGY model Apache-2.0 (repo tag CC-BY-NC-SA-4.0 for the SAU/UAE/unified models) | We used the EGY model only |
| IbrahimAmin/egyptian-arabic-wav2vec2-xlsr-53 (ASR) | Apache-2.0 | Training data includes MGB-3 / YouTube; weights not redistributed |
| openai/whisper-large-v3-turbo (ASR) | MIT | — |
| WavLM-large ECAPA SV checkpoint (`Dongchao/UniAudio`, seed-tts-eval) | MIT (HF tag) | — |
| microsoft/wavlm-large | UniSpeech license (*unverified*, linked from card) | — |
| UTMOS22 | MIT | — |
| DNSMOS (microsoft/DNS-Challenge) | code MIT, docs CC-BY-4.0 | cite the DNSMOS paper |
| charactr/vocos-mel-24khz | MIT | — |

## Voices

- Cloning references are 10 Habibi EGY speakers (dataset Apache-2.0). Speaker consent for
  voice cloning is not stated on the card.
- One reference is the project owner's own voice (listening section d). Its audio is **not** in
  the repo; `configs/listening.yaml` only names the local file path.
- **No generated audio is in the repo.** If audio samples are ever published (e.g. a demo
  page): use only the owner's own voice or clearly consented voices, label them as AI-generated
  (VoxCPM2 card), and do not publish cloned audio of the Habibi speakers.

## Rater data

- Committed files contain only anonymous ids (R1..R8). The owner's first name appears in older
  commits (`results/listening_v2/summary.json`, fixed to `R1` on 2026-12-14) and in three docs
  as the native reviewer of the test sentences. No other rater's name, contact, or free-form
  answer file has ever been committed.
- Before going public decide whether the owner is fine being named; if not, rewrite history
  (or publish a fresh squashed repo) and replace the name in `data/testset/handwritten.yaml`,
  `docs/handwritten_sentences.md`, `docs/archive/handwritten_draft_by_harness_agent.yaml`.

## Must do before making it public

1. **Ask MLOpsMENA (courtesy, not a license requirement):** the report evaluates their model,
   including weaknesses (numbers without the unpublished normalizer, speaker-similarity cost)
   and an open contamination question (`docs/limitations.md`). Give them the report first.
2. Remove the local own-voice paths from `configs/listening.yaml` (replace with a placeholder).
3. Decide on the owner's name in history (see above).
4. Optional cleanup: absolute `/home/<user>` paths in `results/smoke/*/metrics.json`.
5. Keep `LICENSE` (Apache-2.0) for code and our own texts, and add a "Data and model notices"
   section to the README: FLEURS CC-BY-4.0 attribution, Habibi EGY Apache-2.0, models under
   their own licenses, no weights or audio redistributed.

## Nothing blocking

No secrets, no audio, no weights, no third-party data under a no-redistribution license, and no
other person's personal data are in the repository. With the five steps above it can be
published as a portfolio evaluation project.
