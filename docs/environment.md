# Environment

## Reference machine (phase A)

| Item | Value |
|---|---|
| Laptop | ASUS TUF Dash F15 (FX517ZR) |
| GPU | NVIDIA GeForce RTX 3070 Laptop, 8 GB, sm_86 (Ampere) |
| Driver | 616.64 (Windows host), CUDA UMD 13.4 |
| OS | Windows 11 + WSL2 Ubuntu (all work runs inside WSL) |
| Display | External HDMI monitor is driven by the NVIDIA GPU → ~2.2 GB VRAM used at idle |
| Python | CPython 3.14.9 (uv-managed) |
| torch | 2.15.0+cu132 (PyPI wheel) |
| torchaudio | 2.11.1+cu132 (PyPI) |
| voxcpm | 2.0.3 |
| transformers | 5.27.1 |
| uv | 0.13.5 |

Exact versions of every package are in `uv.lock`; each run also records them in its
`metrics.json` (`environment` block).

## Two ways to get the environment

### 1. Clean install (anyone)

```bash
uv sync
```

`uv.lock` pins every package. torch comes from PyPI, whose Linux wheels ship CUDA 13.x
runtime libraries (needs a driver new enough for CUDA 13; Turing/sm_75 or newer).
For an older driver, override torch to a CUDA 12.x build, e.g.:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.*" "torchaudio==2.11.*"
```

(not lock-tracked; record it if you do this).

### 2. Local reuse on the reference machine (no torch re-download)

The machine already had torch 2.15.0 (cp314) in the shared uv cache from the
`rewirekg` project. Pinning the project to Python 3.14 and the same torch version makes
`uv sync` hard-link the cached wheel, so only the missing packages were downloaded. This is
the normal uv cache, not a shared or system-site-packages venv, so the project environment
stays isolated and is identical to the clean path.

## Hugging Face cache

Default location (`~/.cache/huggingface`). Base model ≈ 4.96 GB, LoRA files ≈ 75 MB.
`optimizer.pth` / `scheduler.pth` / `training_state.json` in the LoRA repo are not
downloaded (training-only).
