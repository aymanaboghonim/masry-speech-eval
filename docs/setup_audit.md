# Setup audit: following the Masry-Speech model card

Goal: check how easy it is for someone outside the team to go from the model card
(LoRA repo revision `dadd9311a2d7694e77883f57e24f8a3aec91d302`, uploaded 2026-12-01) to working
audio. Every error, missing piece, or guess needed along the way is logged here.
Times are UTC. Environment: see [environment.md](environment.md).

Severity: **blocker** = cannot run without a fix · **major** = runs, but likely to break or
mislead users · **minor** = friction or docs.

## Summary for the model authors

| # | Finding | Severity | Suggested fix |
|---|---|---|---|
| 1 | Loading peaks at ~13–14 GB **host RAM** (model built in fp32 on CPU, then the 4.6 GB checkpoint loaded on top). On a 12 GB WSL VM this went into swap for 20+ min and made the whole laptop unresponsive (disk at 100%). | **major** · category: upstream library (+ model-card docs; made visible by the 12 GB WSL cap) | Not caused by the Masry LoRA. Source: `voxcpm/model/voxcpm2.py` `VoxCPM2Model.from_local` (~L1111–1183): `cls(config, …)` builds params on CPU in default fp32, then `model.to(bf16)`, then `load_file(model.safetensors)` loads the whole 4.6 GB state dict into RAM, then `load_state_dict` copies it, and only then `.to(device)`. Related upstream: issue OpenBMB/VoxCPM#261 "Fix High Memory Usage" (open), and the fix PR we opened, https://github.com/OpenBMB/VoxCPM/pull/485 (open, pending maintainer review). Harness workaround: `masry_eval.lowmem.from_local_lowmem`. It builds bf16 on the GPU, recomputes the RoPE buffers on the CPU exactly as upstream does, and streams the checkpoint tensor by tensor. **Equivalence PASS: all 403 tensors bit-identical** (`scripts/verify_low_memory.py`). Full-size load: 7.2 s, 6.0 GB peak RSS, of which about 5 GB is GPU memory mirrored by WSL2. An intermediate variant that built on the GPU without the RoPE fix differed by 1 bf16 ulp in 6 RoPE buffers. Generation is not bit-deterministic even upstream-vs-upstream, so equivalence is checked on weights and buffers. Card should state the ≥16 GB RAM requirement or document the low-memory path. |
| 2 | The "dedicated Egyptian Text Normalizer" (e.g. `٨٥٪ → خمسة وتمانين فالمية`) is **not in the repo**, and the example uses `normalize=False`. voxcpm's built-in `normalize=True` uses `wetext` (zh/en rules), not Egyptian Arabic. The headline claim cannot be reproduced. | **major** | Publish the normalizer (code or package) and show it in the example, or remove the claim. |
| 3 | `snapshot_download("OpenBMB/VoxCPM2")` uses a different casing than the canonical `openbmb/VoxCPM2`. The HF cache folder name is built from the string as typed, so anyone who already has `openbmb/VoxCPM2` cached downloads the 4.96 GB again. | minor (bandwidth) | Use `openbmb/VoxCPM2`. Same fix for `base_model` in `lora_config.json`. |
| 4 | `snapshot_download(repo_id)` without `allow_patterns` also downloads the training-only `optimizer.pth`, `scheduler.pth` and `training_state.json`. | minor | `allow_patterns=["lora_weights.safetensors", "lora_config.json"]`, or move the training state to a branch. |
| 5 | `VoxCPM(..., lora_weights_path=...)` only **prints** `Loaded N, skipped M` and never raises. A wrong or partial adapter runs silently as the plain base model. | major (upstream) | Check `skipped == 0` after loading; this harness treats it as an error. |
| 6 | The card imports `LoRAConfig` from `voxcpm.model.voxcpm` (the VoxCPM **v1** class). VoxCPM2 has its own class (`voxcpm.model.voxcpm2.LoRAConfig`) with a different default `target_proj_modules`. **No effect for this adapter**, because `lora_config.json` lists every field explicitly and `enable_proj=false`, but it is fragile. | minor | Import from `voxcpm.model.voxcpm2`. |
| 7 | Gated access needs a form (name, affiliation, intended use) and an HF token. The card's Quickstart doesn't mention login, so the first `snapshot_download` fails with `GatedRepoError 401`. | minor | Add `hf auth login` plus the gate link to the Quickstart. |
| 8 | `pip install torch voxcpm ...` gives no versions. voxcpm 2.0.3 pulls a heavy tree (gradio, funasr, modelscope, datasets, umap-learn…): the venv is ~6.6 GB. On the CUDA 13.2 PyTorch index there is no `torchaudio`; the PyPI build has to be used. | minor | Pin tested versions (e.g. `voxcpm==2.0.3`, `torch>=2.5`). |

## Chronological log

| Time (UTC) | Step | Observation |
|---|---|---|
| 11:31 | Install | `uv sync` with `voxcpm==2.0.3` on Python 3.14 + torch 2.15.0 resolves and installs cleanly (~7 min, mostly the dependency tree). Importing gives a harmless `torch.jit.script` FutureWarning on Python 3.14. |
| 11:31 | Install | `torchaudio` is missing from the PyTorch `cu132` index. PyPI `torchaudio==2.11.1` (requires `torch>=2.11`) works with torch 2.15. |
| 11:40 | API | Read `voxcpm.core`: two `LoRAConfig` classes (#6), and LoRA key mismatches are only printed (#5). Default `load_denoiser=True` fetches a ModelScope model from a second hub; the card correctly turns it off. |
| 11:40 | Access | No HF token on the machine → `GatedRepoError 401` on every file of the LoRA repo (#7). |
| 11:48 | Download | `openbmb/VoxCPM2` @ `7936080b` downloaded: 4.96 GB (model.safetensors 4.58 GB, audiovae.pth 377 MB). |
| 11:49–12:00 | Load | First load via the upstream path: process reached 88% of 12 GB VM RAM, swapped, and had not finished loading after 21 min; killed (#1). Cause read in `VoxCPM2Model.from_local`: `cls(config, ...)` builds fp32 params on CPU, then `.to(bf16)`, then `load_file()` materialises the full state dict. |
| 12:01 | Access | With a fine-grained token (read access to gated repos), LoRA files download fine: `lora_weights.safetensors` 72.4 MB, 4 audio samples (~7.7 s each, 48 kHz). `lora_config.json`: r=32, alpha=32, LM+DiT q/k/v/o, `enable_proj=false`. Matches the card's architecture section. |
| 12:03 | Load | Same load with `low_memory_init` (GPU, bf16 construction): 29.4 s, ~2 GB RSS, 9.5 GB host RAM still free, swap unchanged. LoRA: 0 skipped keys. |
| 12:10 | Card run | `scripts/model_card_example.py --low-memory` (card code verbatim except #3/#4 and the low-memory wrapper): `Loaded 384 LoRA parameters, skipped 0`, wrote 48 kHz `results/model_card/output_egyptian.wav`. **Conclusion: with the RAM caveat (#1) and a login (#7), the card's example works as written.** In `HF_HUB_OFFLINE=1` mode it fails because a sha-pinned download records no `refs/main`. That is expected HF behaviour, not a card issue. |
| 12:01 | Card | Read the card's code (#2, #3, #4). Card recommends prepending `"، "` as an onset buffer; the harness mirrors that via `generation.text_prefix`. The card lists exact transcripts for the 4 samples; useful for prompt-based cloning and CER in phase B. |


### 2026-12-13 — WSL2 / Windows commit exhaustion during generation

Under WSL2, the VM's RAM (including page cache and memory the guest has freed but not yet
returned) and the CUDA allocations all count against the Windows commit limit (33 GB here).
- A package install running alongside generation pushed the VM to 17.7 GB of commit. Windows
  logged "low virtual memory" and restarted the WSL VM; generation was interrupted with no data
  lost.
- Mitigations in `scripts/run_all.sh`:
  - no concurrent heavy jobs;
  - a per-stage cgroup cap;
  - a watchdog that stops a stage when Windows free commit falls below a floor;
  - a wait for at least 8.5 GB of free commit before any GPU stage;
  - an automatic resume.
- Category: environment (WSL2 + 16 GB host). Not a model problem.
- **Second occurrence, 14:39Z, at latency-stage load.** Windows logged low virtual memory again
  (vmmemWSL 17.8 GB) and restarted the VM. Two things added up:
  - `safetensors.safe_open` memory-maps the 4.6 GB checkpoint, and those pages stay in the
    guest page cache. Under WSL2 that cache is backed by Windows commit.
  - That stacked on top of the about 5 GB of CUDA memory that WSL mirrors, plus a test run I
    had started at the same time.

  Fix: `masry_eval.lowmem.iter_safetensors_uncached` reads each tensor with `pread` and drops
  its byte range from the cache right away.
  - Measured on the real checkpoint, page-cache growth during a full read went from +4.4 GB to
    +4 MB.
  - All 577 tensors are bit-identical to `safe_open` (`tests/test_lowmem.py` plus a one-off
    check on the full file).
  - Generations made before this change used the `safe_open` path. Their weights are the same,
    because the loader equivalence check compares weights, so the outputs are unaffected.
- **Third occurrence, 15:20Z, during SIM scoring.** The VM was not restarted this time.
  - Windows free commit fell to 175 MB. The watchdog stopped the stage before the VM was
    restarted.
  - The guest page cache was at 8.1 GB: model checkpoints and audio read by earlier stages.

  Fix: `scripts/drop_page_cache.py` runs `posix_fadvise(DONTNEED)` on every file we own under
  the HF/torch/uv caches, `data/`, `results/` and the venvs. No root is needed, and the files
  themselves are not touched.
  - `run_all.sh` calls it before every stage, and before the watchdog would stop a stage.
  - Measured: page cache 7.8 GB → 1.3 GB in about 2 s.
  - No further incidents after this.
