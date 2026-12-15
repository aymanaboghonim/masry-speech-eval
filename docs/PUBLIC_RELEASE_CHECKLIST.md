# Public release checklist

Status: the repository has been **public** since 2026-12-14, and the merged and int8 checkpoints
are on Hugging Face (see [release/PLAN.md](../release/PLAN.md)). This file records what was
checked for the release. It was written from a scan of `git ls-files`, the full git history,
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

## Models used (not redistributed in this repo; referenced by id + revision)

| Model | License | Notes |
|---|---|---|
| openbmb/VoxCPM2 | Apache-2.0 | Card forbids impersonation/fraud/disinformation and asks that AI audio be labeled |
| MLOpsMENA/Masry-Speech (LoRA) | Apache-2.0 | Gated (accept terms on HF); "use responsibly". The merged and int8 derivatives are published under the MLOpsMENA org with the same access terms |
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

- Tracked files use anonymous ids only (R1..R8). On 2026-12-14 the last personal names were
  removed from the working tree: the owner's name (listening summary, a draft header), the
  owner's name inside the own-voice transcript, and local own-voice file paths.
- Older commits still contain the owner's first name (never any other rater's name, contact or
  answer file). The repository was published with its full history, not squashed.

## Commercial use

What each component allows, for anyone reusing this repository or its findings commercially.
This evaluation redistributes **no weights and no audio**; the table is about using the models
and data themselves.

| Component | License | Commercial use |
|---|---|---|
| This repo's code, configs, our own test sentences | Apache-2.0 | Yes |
| openbmb/VoxCPM2 | Apache-2.0 ("free for commercial use") | Yes; card forbids impersonation/fraud and asks to label AI audio |
| MLOpsMENA/Masry-Speech LoRA | Apache-2.0 (gated, responsible-use agreement) | Yes, under the license; the merged and int8 derivatives are under the MLOpsMENA org with the same access terms |
| Habibi-TTS EGY model | Apache-2.0 (other Habibi models CC-BY-NC-SA-4.0) | EGY: yes. **SAU/UAE/unified Habibi models: no** (non-commercial) |
| SWivid/Habibi dataset, EGY texts | Apache-2.0 (SAU subset CC-BY-NC-SA) | EGY: yes |
| FLEURS texts | CC-BY-4.0 | Yes, with attribution |
| Egyptian wav2vec2 ASR (IbrahimAmin) | Apache-2.0 | Yes (eval tool; its training data includes MGB-3, whose terms are research-oriented and unverified) |
| Whisper large-v3-turbo | MIT | Yes |
| UTMOS22, DNSMOS code, WavLM SV checkpoint, Vocos | MIT | Yes |
| microsoft/wavlm-large | UniSpeech license (unverified) | Check before commercial use |
| Training data of VoxCPM2 / Masry-Speech | not stated on the cards | Unknown; not our concern for an evaluation, but relevant for anyone deploying |

Nothing non-commercial is used by the evaluation itself (we used only the Apache-2.0 EGY
Habibi model and EGY subset).

## Release steps

1. **Share the findings with MLOpsMENA (courtesy, not a license requirement):** the report evaluates their model,
   including weaknesses (numbers without the unpublished normalizer, speaker-similarity cost)
   and an open contamination question (`docs/limitations.md`). Proposed to them as a
   [model-card PR](https://huggingface.co/MLOpsMENA/Masry-Speech/discussions/2), open as of 2026-12-15.
2. ~~Remove the local own-voice paths~~ (done 2026-12-14).
3. ~~Decide on the owner's name in older commits~~ (history published as is, see above).
4. ~~Absolute home paths in `results/smoke/`~~ (done 2026-12-14).
5. ~~Keep `LICENSE` (Apache-2.0) for code and our own texts, and add a "Data and model notices"
   section to the README~~ (done): FLEURS CC-BY-4.0 attribution, Habibi EGY Apache-2.0, models under
   their own licenses, no weights or audio redistributed.

## Nothing blocking

No secrets, no audio, no weights, no third-party data under a no-redistribution license, and no
other person's personal data are in the repository.
