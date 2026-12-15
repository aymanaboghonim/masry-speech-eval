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
- The main latency numbers (docs/results.md) use the plain PyTorch `voxcpm` runtime, mostly with
  `optimize=False`, as the model card recommends. The merged checkpoint was also tested on
  vLLM-Omni (below). Nano-vLLM-VoxCPM and llama.cpp-omni were not tested.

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

- Done since the first version: the LoRA was merged and run on vLLM-Omni
  ([results_quant.md](results_quant.md)).
- Test the int8 checkpoint on a 4–6 GB GPU, and vLLM-Omni on a larger card and with concurrent
  requests.

## Test-text quality (found during the pilot listening test)

- The Habibi EGY items are verbatim transcripts of spontaneous broadcast speech. 45 of 100 are
  flagged for disfluencies, cut-off words, mid-clause fragments or inconsistent spelling
  (`scripts/flag_text_quality.py`). Such texts are poor prompts for judging TTS naturalness,
  and they may also affect the automated metrics.
- FLEURS items are read Modern Standard Arabic, not Egyptian.
- The blind sets (code-switch, normalization, robustness; written for this evaluation by a
  separate agent) are clean by the same check: 1 of 122 flagged.


## vLLM-Omni on an 8 GB GPU (2026-12-14): works with bf16 weights + local workarounds

**Correction (2026-12-14): these runs used bf16 weights, not fp8.** The config set
`quantization: fp8`, but the server logs show `Quantizing 0 layers` and `Online quantization
... took 0.00 seconds`: vLLM-Omni 0.34.0's VoxCPM2 model builds its LM from plain `torch.nn.Linear`
layers, which vLLM's quantization does not touch, so the flag had no effect. The numbers are
vLLM-Omni with bf16 weights, the CPU-stage patch and the small KV-cache/`max_model_len` config.
The system id `masry_vllm_omni_fp8` in the result files is kept for traceability.
Confirmation (same day, no `quantization` key at all):
the server loaded the model with the same `Model loading took 4.5 GiB` (peak 6.6 GB on the
device); our host-memory watchdog then stopped it before generation, because the load needs
~13 GB of Windows commit on this 16 GB laptop.

vLLM-Omni 0.34.0 (vllm 0.34.0, torch 2.14) serves the merged checkpoint on the 8 GB laptop
GPU with bf16 weights and local workarounds. Upstream documents VoxCPM2 only on 24 GB
cards with a 6 GiB KV cache. Files: `scripts/vllm_omni_smoke.sh`, `scripts/vllm_omni_client.py`,
`configs/vllm_omni_voxcpm2_8gb.yaml`.

1. **Double load (upstream issue).** The VoxCPM2 talker builds vLLM's paged LM *and* a full
   native `VoxCPM` model on the GPU before deleting the duplicate LM → CUDA OOM at load on 8 GB.
   Local patch (venv only, original kept as `voxcpm2_talker.py.orig`): with
   `VOXCPM2_CPU_STAGE=1`, build the native model on the CPU (inside `with torch.device("cpu")`,
   because vLLM constructs models under a CUDA default-device context), drop its `base_lm`,
   then move the rest to the GPU. The model loads (4.5 GiB of bf16 weights) with a 256 MiB KV
   cache, `max_model_len` 1024, one sequence. One earlier attempt with this config ran out of
   memory while moving the native model to the GPU; the next attempt, identical except for the
   no-op fp8 flag, loaded, and a later run without the flag loaded too. The first failure
   was most likely a transient lack of free GPU or host memory, not the configuration.
2. **Config:** the 8 GB config disables the unified decode CUDA graph; `enable_incremental_vae`
   must then be false too, or the engine refuses to start.
3. **Loopback (WSL2 `networkingMode=mirrored`).** The server listens on 127.0.0.1 but TCP SYNs
   to it are lost (connection stays SYN-SENT, no kernel drop counters, no firewall rule), while
   a plain Python server on the same port works. Binding `--host 0.0.0.0` and calling the
   machine's LAN IP works. Root cause not pinned down (WSL mirrored-mode handling of vLLM's
   SO_REUSEPORT socket is the main suspect); the workaround is enough for local use.

Smoke result (5 everyday sentences, same jobs/seeds/reference prompts as the PyTorch smoke):

| System | ok | CER w2v | CER Whisper | SIM | RTF | TTFA (stream) | Peak GPU |
|---|---|---|---|---|---|---|---|
| PyTorch merged bf16 | 5/5 | 0.133 | 0.216 | 0.656 | 0.95 | 0.20 s | 5.9 GB allocated |
| PyTorch merged int8 | 5/5 | 0.089 | 0.113 | 0.665 | 1.28 | 0.29 s | 3.9 GB allocated |
| **vLLM-Omni (bf16 weights)** | 5/5 | 0.071 | 0.240 | 0.638 | **0.24** | 0.22 s | 7.0 GB whole device |

- On these 5 sentences vLLM-Omni is **~4× faster** than the PyTorch path; on the full 175 it is
  3.3× (RTF 0.24 after the first, warm-up request,
  which took RTF 3.7).
- Full 175-item run (`docs/results_quant.md`): 175/175 OK, RTF 0.27, quality equal to or
  better than PyTorch bf16 on the automatic metrics; a small blind listening test found no
  audible difference (`docs/results_quant.md`). Generation settings
  differ from the PyTorch path (sampler, seeds, no `retry_badcase`).
- It uses almost the whole 8 GB card; anything else on the GPU (browser video, an external
  display) can make it fail to start.
