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
- Generation on CUDA is not bit-deterministic. Reruns give slightly different audio, which is
  why every metric is reported with a bootstrap confidence interval.
- Hardware: a single RTX 3070 Laptop GPU (8 GB) under WSL2, with the display attached. On
  other GPUs, latency and VRAM will differ.

## Future work

- Run Masry-Speech on a maintained, faster runtime such as vLLM-Omni, which officially supports
  VoxCPM2. This first needs the LoRA merged into the base weights. Then compare speed, and
  check that the audio matches the `voxcpm` runtime (ASR CER and SIM on this test set).
