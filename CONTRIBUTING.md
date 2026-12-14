# Contributing

Thanks for helping evaluate and improve Egyptian-Arabic TTS. Fixes, new experiments, new test
sets and listening-test results are all welcome. Open an issue first for anything larger than a
small fix, so we can agree on the setup before you spend GPU time.

## Set up

Requirements: Linux or WSL2, an NVIDIA GPU with at least 8 GB VRAM, [uv](https://docs.astral.sh/uv/),
and a Hugging Face account that has accepted the
[Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech) gate.

```bash
uv sync                    # exact versions from uv.lock
uv run hf auth login       # read token
uv run pytest              # CPU-only unit tests, no downloads
uv run python scripts/smoke_test.py --config configs/smoke.yaml
```

The scorers (ASR, speaker similarity, MOS predictors) run in a separate environment:
`bash scripts/run_all.sh evalenv`. See `docs/environment.md`.

## Reproduce a result

- Main benchmark: `bash scripts/run_all.sh testset generate gt evalenv habibi latency score aggregate`
  (resumable; every stage skips items already done). Results: `docs/results.md`.
- Merge / quantization / vLLM-Omni: `bash scripts/run_phase2.sh`. Results: `docs/results_quant.md`.
- Pinned model revisions and generation settings live in `configs/eval.yaml`.

When you report a reproduction, include the git commit, GPU, driver, and the
`config.resolved.yaml` / provenance JSON that the run wrote.

## Run one metric

```bash
.venv-eval/bin/python scripts/score.py asr_w2v_egy   # or asr_whisper, sim, utmos22, dnsmos
uv run python scripts/aggregate.py
```

`GEN_DIR`, `SCORES_DIR` and `GT_DIR` point a scorer at another set of generated audio.

## Add a system or a test set

- **System:** generate one `<id>.wav` plus `<id>.json` (with `"status": "ok"`) per test item into
  `results/gen/<system>/`, using the same texts, reference prompts and seeds as the existing
  systems. `scripts/generate_habibi.py` and `scripts/vllm_omni_client.py` are worked examples.
  Then run the scorers and the aggregate step.
- **Test set:** a `manifest.jsonl` (one item per line: id, text, subset, reference prompt) and a
  short note on where the texts come from and their license. Texts must be shareable;
  `scripts/build_quant_set.py` is a small example.
- Record any setting that differs from `configs/eval.yaml` (sampler, steps, cfg, seed) in the PR.

## Listening-test results

Blind A/B tests are built by `scripts/build_*listening*.py` and collected with
`scripts/collect_listening.py` (it reads the copy-codes raters send). To share a result, open a
"Listening-test result" issue with the test id, number of raters, attention-check outcome and the
summary lines the collector prints.

**Never commit rater names, contact details, raw answer files, or anyone's own voice recordings.**
Answer folders are gitignored on purpose; keep them that way. Refer to raters as R1, R2, ...

## Good bug reports and fixes

- A bug report has: the exact command, the commit, the full error or the wrong number, and
  what you expected.
- A fix comes with a test where practical (`tests/`, CPU-only, no downloads) and says whether it
  changes any published number. If it does, re-run the affected stage and update the docs in the
  same PR.

## Code style

- Python 3.12, formatted and linted with ruff: `uv run ruff check . && uv run ruff format --check .`
- Small scripts with a docstring that shows how to run them; library code in `src/masry_eval/`.
- Keep runs resumable and deterministic (fixed seeds, pinned revisions).
- Do not commit audio, model weights, checkpoints or caches; `results/` keeps JSON/metrics only.

## License

By contributing you agree that your contribution is licensed under Apache-2.0, like the rest of
the code.
