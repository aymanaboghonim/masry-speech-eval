# masry-speech-eval

Reproducible evaluation harness for **[MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech)**,
an Egyptian-Arabic, code-switching text-to-speech LoRA adapter on top of
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2).

> **Status (2026-12-14):** evaluation complete. A community evaluation, run by a member of the
> MLOpsMENA community (Ayman Aboghonim); not an official MLOpsMENA release.
> - **Phase 1 (done):** automatic benchmark (ASR CER, speaker similarity, MOS predictors) and a
>   blind listening test with 6 native raters vs base VoxCPM2 and Habibi-TTS:
>   [docs/results.md](docs/results.md).
> - **Phase 2 (done):** merged LoRA, int8/int4 weight-only quantization, and vLLM-Omni serving on
>   an 8 GB GPU, plus a small blind listening check of vLLM-Omni vs PyTorch:
>   [docs/results_quant.md](docs/results_quant.md).
> - Caveats: [docs/limitations.md](docs/limitations.md). Before going public:
>   [docs/PUBLIC_RELEASE_CHECKLIST.md](docs/PUBLIC_RELEASE_CHECKLIST.md).

## What this repo does

| Phase | Goal | Status |
|---|---|---|
| 1 | Reproducible setup, objective benchmark vs base VoxCPM2 and Habibi-TTS, blind listening test | done ([results](docs/results.md), [methodology](docs/methodology.md), [setup audit](docs/setup_audit.md)) |
| 2 | Deployment: merged checkpoint, int8/int4, vLLM-Omni on 8 GB, listening check | done ([results](docs/results_quant.md)); release drafts in [release/](release/) |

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

## Data and model notices

- No model weights and no audio are redistributed here; models are referenced by id and pinned
  revision and keep their own licenses (VoxCPM2 and Masry-Speech: Apache-2.0; see
  [docs/PUBLIC_RELEASE_CHECKLIST.md](docs/PUBLIC_RELEASE_CHECKLIST.md) for every model used).
- Test-set texts from **FLEURS** (Google, ar_eg split) are used under
  [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/); attribution: Conneau et al.,
  "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", 2022.
- Test-set texts and reference transcripts from the EGY subset of
  [SWivid/Habibi](https://huggingface.co/datasets/SWivid/Habibi) are used under Apache-2.0.
- The handwritten blind sets and everyday sentences were written for this project and are
  released with the code under Apache-2.0.
- Listening-test raters are anonymous (R1, R2, ...); no answers, names or recordings are stored.

## License

Code: Apache-2.0 (see [LICENSE](LICENSE)). Model weights are under their own licenses
(VoxCPM2 and Masry-Speech are Apache-2.0 per their model cards).
