# masry-speech-eval

Reproducible evaluation harness for **[MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech)**,
an Egyptian-Arabic, code-switching text-to-speech LoRA adapter on top of
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2).

> **Status:** internal. Phase B (objective benchmark) is complete: see
> **[docs/results.md](docs/results.md)**, with the caveats in [docs/limitations.md](docs/limitations.md)
> and the independent review in [docs/review.md](docs/review.md). Not yet published.

## What this repo does

| Phase | Goal | Status |
|---|---|---|
| A | Reproducible environment, audit of the model-card setup, smoke test (loads? fits in 8 GB? sane audio? VRAM / latency / RTF) | done ([setup audit](docs/setup_audit.md)) |
| B | Objective benchmark: intelligibility (CER/WER via ASR), speaker similarity, MOS predictors, code-switch accuracy, comparison vs base VoxCPM2 and Habibi-TTS | done ([results](docs/results.md), [methodology](docs/methodology.md)) |
| C | Blind listening test + final report | planned |

## Quick start

Requirements: Linux or WSL2, NVIDIA GPU with ≥ 8 GB VRAM, a recent driver (the default
PyPI torch build targets CUDA 13.x), [uv](https://docs.astral.sh/uv/), a Hugging Face account.

```bash
git clone <this repo> && cd masry-speech-eval
uv sync                       # creates .venv from uv.lock (exact versions)
uv run hf auth login          # Read token; Masry-Speech is gated (auto-approved)
# accept the gate once at https://huggingface.co/MLOpsMENA/Masry-Speech
uv run pytest                 # CPU-only unit tests
uv run python scripts/smoke_test.py --config configs/smoke.yaml
```

Downloads on first run: ~4.96 GB (VoxCPM2 base) + ~75 MB (LoRA + samples).
Results go to `results/smoke/<run_id>/` (`metrics.json`, `config.resolved.yaml`, `*.wav`).

Full phase-B pipeline (resumable; memory-guarded for 16 GB hosts under WSL2):

```bash
bash scripts/run_all.sh testset generate gt evalenv habibi latency score aggregate
```

See [docs/environment.md](docs/environment.md) for the exact environment, CUDA notes, and
how the local machine reuses an existing torch install without re-downloading.

## Layout

```
configs/            YAML run configs (pinned model revisions, texts, generation params)
src/masry_eval/     library: config validation, model loading, profiling, audio, provenance
scripts/            entry points (smoke_test.py, ...)
tests/              unit tests (no GPU / no downloads)
docs/               environment, setup audit, evaluation plan
results/            run outputs; audio is gitignored, metrics JSON is kept
```

## Reproducibility rules

- Model revisions are pinned by commit sha in configs; the resolved LoRA sha is recorded per run.
- Every run writes its resolved config and environment provenance (package versions, GPU, git commit).
- Fixed seeds; warm-up run before timing; CUDA-synchronized timers.
- A LoRA that loads with skipped/mismatched keys is a hard error (upstream only prints a warning).

## Contributing and feedback

Fixes, experiments and listening-test results are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
Use the issue templates for [bug reports](.github/ISSUE_TEMPLATE/bug_report.md),
[experiment proposals](.github/ISSUE_TEMPLATE/experiment_proposal.md) and
[listening-test results](.github/ISSUE_TEMPLATE/listening_result.md). Never commit rater names,
raw listening answers, audio or model weights.

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)). Model weights are under their own licenses
(VoxCPM2 and Masry-Speech are Apache-2.0 per their model cards).
