# Limitations

## Runtime library

Facts checked on 2026-12-13.

- Masry-Speech depends on the `voxcpm` Python library. Its last PyPI release is 2.0.3, from
  2026-05-11.
- Upstream (OpenBMB/VoxCPM):
  - the last merge was on 2026-11-05;
  - 76 pull requests are open and reviews are slow;
  - there is no CI at all; the only workflow publishes to PyPI on release;
  - 5 of its own tests (`tests/test_training_data.py`) fail on `main`.
- **Memory on load:** `VoxCPM2Model.from_local` in voxcpm 2.0.3 peaks above 7 GB of host RAM.
  We observed 12–14 GB here under WSL2 (docs/setup_audit.md #1).
  - A fix is proposed in https://github.com/OpenBMB/VoxCPM/pull/485. It is unmerged. With it,
    host RAM on load is 1.63 GB on an RTX 3070.
  - Until it is merged, users need either this repo's workaround (`src/masry_eval/lowmem.py`,
    bit-exact, see docs/methodology.md) or the fork branch
    `aymanaboghonim/VoxCPM@fix/voxcpm2-low-ram-load`.
- The official README lists faster alternative runtimes:
  - Nano-vLLM-VoxCPM, which supports LoRA at runtime;
  - vLLM-Omni, with official VoxCPM2 support;
  - llama.cpp-omni, using GGUF.
- All latency numbers here use the plain PyTorch `voxcpm` runtime with `optimize=False`, as the
  model card recommends. We have not tested whether the Masry LoRA works with the faster
  runtimes.

## Training data and contamination (open)

- **Masry training data:** the Masry-Speech card says only "300+ hours of curated colloquial
  Egyptian speech". It names no corpora.
  - We cannot rule out that it overlaps our Habibi EGY (MGB-3-derived) or FLEURS ar_eg test
    items or speakers.
  - If it does, its gains on those blocks would be inflated. The blind blocks (110 items,
    written for this evaluation) cannot be in anyone's training data.
- **Habibi-TTS:** it was trained on the Habibi corpus. Our Habibi EGY items come from that
  corpus's test split.
  - Speaker overlap between its train and test splits is not verified here. MGB-3 test
    speakers are TV hosts who may also appear in training.
  - Habibi-TTS is in-domain on that block.
- **Speaker id 0:** speaker_id `0` covers 9 of the 100 Habibi targets and may be an
  unknown-speaker bucket.
  - The 10 reference speakers are disjoint from the target speaker ids.
  - No reference utterance is a target.
- **Card normalizer not available:** the card describes an "Egyptian Text Normalizer" that
  turns numbers into spoken Egyptian. It is not published, and the card's own example uses
  `normalize=False`.
  - The normalization block therefore measures the model reading raw digits, without that
    normalizer.

## Evaluation design

- Base VoxCPM2 is run with the Masry model-card settings (`cfg_value=1.5`, the `"، "` prefix).
  Those may not be optimal for the base model.
- Intelligibility is measured through ASR models, which have their own error on Egyptian
  speech. The ground-truth rows give each ASR's floor.
  - The wav2vec2 Egyptian ASR cannot output Latin script. Code-switch items are therefore also
    scored with Whisper.
- The MOS predictors (UTMOS22, UTMOSv2, DNSMOS) are trained on English or noise-suppression
  data. They are indicative only for Arabic.
- Reference-prompt gender comes from an F0 heuristic, not from metadata.
- **Asymmetric retries:** VoxCPM runs with `retry_badcase=True`, as the card recommends. It
  regenerates when an output looks too long, and Habibi-TTS has no equivalent.
  - This can lower VoxCPM's failure rate and raise its RTF.
- **Code-switch scoring:** neither ASR spells English words in Latin script. The Egyptian
  wav2vec2 cannot, and Whisper in Arabic mode transliterates them.
  - So code-switch CER is inflated for every system.
  - English-word recall mostly measures Whisper's choice of script.
  - An "Arabic-only CER" was tried and withdrawn as invalid (docs/review.md #1). Judging
    code-switching needs human listening.
- **Digits in references:** 6 non-normalization references contain digits: 4 FLEURS items and
  cs_18 ×2. wav2vec2 outputs words, so those items carry extra CER for every system.
- **Duration outlier:** it uses one median pooled across systems, so a system with a
  systematically different speaking rate shifts the threshold.
- **Long items:** wav2vec2 decodes in fixed 20 s windows. On long paragraphs, words cut at
  window edges add a little error.
- **Provenance:**
  - The generation `_run.json` files are rewritten on each resumed session, so they record the
    last session's commit. The VoxCPM runs were made from a dirty tree at 66c483c/68ab8a1.
    Generation settings are in each per-item JSON.
  - Generated audio is not committed, because of its size. Scores can be recomputed only after
    regenerating it.
  - UTMOSv2 weights come from its git package and are not pinned by revision.
- Generation on CUDA is not bit-deterministic. Reruns give slightly different audio, which is
  why every metric is reported with a bootstrap confidence interval.
- Hardware: a single RTX 3070 Laptop GPU (8 GB) under WSL2, with the display attached. On
  other GPUs, latency and VRAM will differ.

## Future work

- Run Masry-Speech on a maintained, faster runtime such as vLLM-Omni, which officially supports
  VoxCPM2. This first needs the LoRA merged into the base weights. Then compare speed, and
  check that the audio matches the `voxcpm` runtime (ASR CER and SIM on this test set).

## Test-text quality (found during the pilot listening test)

- The Habibi EGY items are verbatim transcripts of spontaneous broadcast speech. 45 of 100 are
  flagged for disfluencies, cut-off words, mid-clause fragments or inconsistent spelling
  (`scripts/flag_text_quality.py`). Such texts are poor prompts for judging TTS naturalness,
  and they may also affect the automated metrics.
- FLEURS items are read Modern Standard Arabic, not Egyptian.
- The blind sets (code-switch, normalization, robustness; written for this evaluation by a
  separate agent) are clean by the same check: 1 of 122 flagged.


## vLLM-Omni on an 8 GB GPU (2026-12-14): loads, but no audio produced

We tried serving the merged checkpoint with vLLM-Omni 0.34.0 (vllm 0.34.0, torch 2.14,
`scripts/vllm_omni_smoke.sh`, `configs/vllm_omni_voxcpm2_8gb.yaml`). Upstream documents
VoxCPM2 only on 24 GB cards with a 6 GiB KV cache. Result: **no audio was generated**; the
attempt was stopped at its time box. Attempt records: `artifacts/smoke/vllm_omni_attempts.json`
(local), logs `results/logs/vllm_omni_*.log` (local).

What we found, in order:
1. **Stock load does not fit 8 GB.** The VoxCPM2 talker builds vLLM's paged LM *and* a full
   native `VoxCPM` model on the GPU, then deletes the duplicate LM. Peak > 8 GB → CUDA OOM
   during load, whatever the KV-cache size.
2. **Local patch** (in the venv, not in this repo; original kept as `voxcpm2_talker.py.orig`):
   with `VOXCPM2_CPU_STAGE=1`, build the native model on the CPU (inside
   `with torch.device("cpu")`, because vLLM constructs models under a CUDA default-device
   context), drop its duplicate `base_lm`, then move the rest to the GPU.
   - bf16 (attempts A/B): still OOM while moving the model to the GPU (~5 GiB allocated).
   - **fp8 weights (attempt C): loads** ("Model loading took 4.5 GiB"); peak device use
     6.5–7.0 GB including the 256 MiB KV cache.
3. The 8 GB config disables the unified decode CUDA graph (memory); the default
   `enable_incremental_vae: true` requires it, so it must also be set to false.
4. **The server never answered HTTP.** It logs "Application startup complete" on
   127.0.0.1:8000, but `/health` and `/v1/models` time out at TCP connect, for minutes, while
   host RAM (5.4 GB of the 8 GB cap) and loopback (a plain `http.server` on 8000 works) are fine.
   We did not find the cause within the time box (suspects: the API-server process blocked
   after startup under WSL2, or the multi-process socket hand-off).

Conclusion for this hardware: the plain PyTorch path (merged bf16 or int8) is what works on
8 GB. vLLM-Omni needs either a ≥16–24 GB card as documented, or more debugging of the
startup hang plus an upstream fix for the double load. fp8 output quality was not measured.
