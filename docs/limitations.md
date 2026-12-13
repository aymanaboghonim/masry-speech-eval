# Limitations

## Runtime library

- Masry-Speech runs on the `voxcpm` Python library.
  - Its last PyPI release is 2.0.3, from 11 May 2026.
  - The GitHub repo (OpenBMB/VoxCPM) still merges pull requests (last push 9 Nov 2026), but
    triage is slow: more than 60 PRs are open.
- The official README lists faster alternative runtimes:
  - Nano-vLLM-VoxCPM, which supports LoRA at runtime;
  - vLLM-Omni, with native VoxCPM2 support;
  - llama.cpp-omni, using GGUF.
- Upstream has no CI on pull requests; its only GitHub workflow publishes to PyPI. Five tests in
  `tests/test_training_data.py` already fail on `main`.
- All latency numbers in this report use the plain PyTorch `voxcpm` runtime with
  `optimize=False`, as the model card recommends.
- We have not tested whether the Masry LoRA works with the faster runtimes. That is a possible
  future experiment.
- The upstream loader needs about 13–14 GB of host RAM (docs/setup_audit.md #1). This harness
  uses a bit-exact low-memory loader instead (docs/methodology.md).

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
