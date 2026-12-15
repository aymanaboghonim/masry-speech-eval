# masry-speech-eval

A community evaluation of **[MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech)**,
the Egyptian-Arabic text-to-speech model released by MLOpsMENA as a LoRA adapter on
[openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2). It was run by Ayman Aboghonim, a
member of the MLOpsMENA community; it is not an official MLOpsMENA release.

The goal is to give the community reproducible numbers, setup notes and deployment recipes. It
covers an automatic benchmark against base VoxCPM2 and Habibi-TTS, blind listening tests with
native speakers, and deployment on an 8 GB GPU: a merged checkpoint, int8/int4 quantization
and vLLM-Omni serving. A summary for the model authors is proposed as a
[pull request on the model card](https://huggingface.co/MLOpsMENA/Masry-Speech/discussions/2).

## Status (2026-12-14)

- **Phase 1, evaluation: done.** Automatic benchmark on 170 clean items plus blind code-switch,
  normalization and robustness sets; blind listening test with 6 native raters.
  [docs/results.md](docs/results.md)
- **Phase 2, deployment: done.** Merged LoRA, int8/int4 weight-only quantization, vLLM-Omni on
  an 8 GB GPU, and a small blind listening check of vLLM-Omni.
  [docs/results_quant.md](docs/results_quant.md)

## Published checkpoints

Both use the same access terms (gate) as Masry-Speech and appear in its model tree.

| Hugging Face repo | What it is |
|---|---|
| [MLOpsMENA/Masry-Speech-merged](https://huggingface.co/MLOpsMENA/Masry-Speech-merged) | LoRA merged into VoxCPM2, bf16 (4.6 GB); loads with stock `voxcpm`; includes the vLLM-Omni 8 GB recipe |
| [MLOpsMENA/Masry-Speech-merged-int8](https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8) | int8 weight-only, safetensors (2.45 GB); loads with the included `load_int8.py` |

## Key results at a glance

Quality on the 170 clean plain-Arabic items (`common_clean`; CER with an Egyptian wav2vec2 ASR,
speaker similarity with WavLM-large ECAPA):

| | Habibi-TTS (EGY) | **Masry-Speech** | base VoxCPM2 |
|---|---|---|---|
| CER ↓ | 0.052 | **0.087** | 0.151 |
| Speaker similarity ↑ | 0.758 | **0.696** | 0.732 |
| Listening, Masry preferred by (CMOS −3..+3, 6 raters) | **+1.33** [+0.88, +1.82] | — | **+0.62** [+0.20, +1.03] |

- The LoRA clearly improves Egyptian intelligibility over base VoxCPM2, but lowers speaker
  similarity (−0.035, Holm p < 1e-4).
- Every automatic metric ranks Habibi-TTS first, yet all 6 listeners preferred Masry-Speech.
  Against base, the preference comes from code-switch sentences (+0.97); on everyday sentences
  the two are indistinguishable (+0.27, CI includes 0).

Deployment on one RTX 3070 Laptop GPU (8 GB), 175 items, paired tests vs merged bf16:

| Variant | Quality | Speed (RTF ↓) | Peak GPU memory |
|---|---|---|---|
| LoRA, unmerged (as released) | reference | 1.04 | — |
| **Merged bf16** | same as LoRA (all metrics n.s.) | **0.90** | 6.1 GB allocated |
| Merged int8 (weight-only) | same (all metrics n.s.) | 1.51 (~1.7× slower) | **4.2 GB** allocated |
| Merged int4 | worse on every metric: rejected | 1.30 | 3.3 GB allocated |
| **vLLM-Omni (bf16 weights)** | no worse on any metric; listeners heard no difference* | **0.27** | 7.2 GB whole device |

\* Blind A/B vs PyTorch bf16, 6 raters passing the attention checks: 4 native adults +0.04
[−0.27, +0.35]; all 6 −0.08 [−0.39, +0.22]. Indicative only. An earlier version of this page
called this run fp8; the logs show no layer was quantized (details in
[docs/results_quant.md](docs/results_quant.md)).

## What the model card claims vs what we found

| Claim | Finding | Details |
|---|---|---|
| Egyptian dialect, better than the base model | Confirmed: CER 0.087 vs 0.151; listeners prefer it (+0.62) | [results](docs/results.md#what-this-says) |
| English technical terms spoken naturally inside Egyptian speech | Supported by listeners: +0.97 vs base and +1.40 vs Habibi-TTS on code-switch sentences. ASR cannot measure it (neither ASR writes English in Latin script) | [listening](docs/results.md#primary-result-6-passing-raters) |
| Zero-shot voice cloning from a short clip | Works, but the LoRA lowers speaker similarity vs base (0.696 vs 0.732) | [results](docs/results.md#what-this-says) |
| 48 kHz audio without an external upsampler | Confirmed: output is 48 kHz | [setup audit](docs/setup_audit.md) |
| Low latency, suitable for voice agents | About real time in PyTorch (RTF 0.92–1.01, first audio 0.24–0.34 s streaming); RTF 0.27 with vLLM-Omni (bf16 weights) | [results](docs/results.md), [deployment](docs/results_quant.md) |
| Egyptian text normalizer (numbers, dates → spoken Egyptian) | Not published, so not reproducible; on raw digits all three systems are weak | [setup audit](docs/setup_audit.md), [results](docs/results.md#what-this-says) |
| Base weights kept frozen (LoRA) | Confirmed: r = 32 on LM + DiT q/k/v/o, 384 tensors, 0 skipped keys | [setup audit](docs/setup_audit.md) |
| Trained on 300+ hours of data | Cannot be verified: the training data is not described, so test-set overlap cannot be ruled out | [limitations](docs/limitations.md#training-data-and-contamination-open) |

## Quick start (uv)

Requirements:
- Linux or WSL2, an NVIDIA GPU with at least 8 GB VRAM, and a recent driver (the default PyPI
  torch build targets CUDA 13.x).
- 16 GB of host RAM for the upstream loader, or use this repo's low-memory loader
  (`src/masry_eval/lowmem.py`); see [setup audit](docs/setup_audit.md) #1.
- [uv](https://docs.astral.sh/uv/) and a Hugging Face account. Masry-Speech is gated: accept its
  terms once at https://huggingface.co/MLOpsMENA/Masry-Speech, then log in with a read token.

```bash
git clone https://github.com/aymanaboghonim/masry-speech-eval.git && cd masry-speech-eval
uv sync                        # .venv with the exact versions from uv.lock
uv run pytest                  # CPU-only unit tests, no downloads
uv run hf auth login           # read token, needed for the gated LoRA
uv run python scripts/smoke_test.py --config configs/smoke.yaml   # GPU: loads, generates, measures
```

The first smoke run downloads about 4.96 GB (VoxCPM2) and 75 MB (LoRA). Results go to
`results/smoke/<run_id>/`. Full pipelines (resumable, memory-guarded for 16 GB WSL2 hosts):

```bash
bash scripts/run_all.sh testset generate gt evalenv habibi latency score aggregate   # phase 1
bash scripts/run_phase2.sh                                                            # phase 2
```

More: [CONTRIBUTING.md](CONTRIBUTING.md) (run one metric, add a system),
[docs/environment.md](docs/environment.md) (exact environment and CUDA notes), and
[release/HOWTO_vllm_omni_8GB.md](release/HOWTO_vllm_omni_8GB.md) (vLLM-Omni on 8 GB).

## Repository layout

```
configs/              run configs: pinned model revisions, generation settings, vLLM-Omni 8 GB config
data/testset/         test-set texts and metadata (no audio)
docs/                 results, methodology, limitations, setup audit, review, release checklist
envs/                 separate environment for the scorers (ASR, similarity, MOS)
listening_portable*/  blind listening-test page template and answer keys (no answers)
listening_test/       first, server-based listening test
release/              published model cards, release status, int8 loader, and the vLLM-Omni 8 GB recipe and patch
results/              metrics, per-item scores and reports (audio is not committed)
scripts/              entry points: generation, scoring, aggregation, listening tests, merge, quantization
src/masry_eval/       library: config, model loading, low-memory loader, profiling, metrics
tests/                CPU-only unit tests
```

## Reproducibility

- Model revisions are pinned by commit sha; every run records its resolved config, package
  versions, GPU and git commit.
- Fixed seeds, warm-up before timing, CUDA-synchronized timers.
- A LoRA that loads with skipped or mismatched keys is a hard error (upstream only prints it).

## Limitations

- One GPU (8 GB laptop), batch size 1; speed numbers depend on it.
- Automatic metrics disagree with listeners here; listening tests are small (6 raters,
  volunteers, mixed headphones).
- Code-switching cannot be scored by ASR; numbers were tested as raw digits because the
  normalizer is not published.
- Masry-Speech's training data is undisclosed, so overlap with the Habibi/FLEURS test items
  cannot be ruled out.

Full list: [docs/limitations.md](docs/limitations.md).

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

Code, configs and our own test sentences: Apache-2.0 (see [LICENSE](LICENSE)). Models and
third-party data keep their own licenses (above).

## Acknowledgements

- The **MLOpsMENA** team, for building and openly releasing Masry-Speech and for the community
  around it.
- **OpenBMB**, for VoxCPM2.
- The **Habibi-TTS** authors (SWivid), for the Egyptian model and dataset used as a comparison.
- **FLEURS** (Google), for the Egyptian-Arabic test sentences.
- The open tools this work relies on: uv, PyTorch, torchao, vLLM and vLLM-Omni, the Egyptian
  wav2vec2 ASR (IbrahimAmin), Whisper (OpenAI), WavLM, UTMOS22 and DNSMOS.
- The volunteer listeners who gave their time to the blind tests.
