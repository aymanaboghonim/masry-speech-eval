# Serving Masry-Speech with vLLM-Omni on an 8 GB GPU

Result on an RTX 3070 Laptop (8 GB), Windows 11 + WSL2 Ubuntu, merged Masry-Speech checkpoint,
bf16 weights: **175/175 sentences OK, RTF 0.27 (3.3× faster than PyTorch bf16), streaming
time-to-first-audio 0.22 s, peak 7.2 GB on the device.** Automatic metrics equal to or better than
PyTorch bf16 (see the evaluation repo, `docs/results_quant.md`). In a small blind listening test (6 raters
passing the attention checks) listeners heard no difference: 4 native adults CMOS +0.04
[−0.27, +0.35], all 6 −0.08 [−0.39, +0.22]; indicative only.

Upstream documents VoxCPM2 on vLLM-Omni only for 24 GB cards (6 GiB KV cache). On 8 GB it needs
a small config and **one source patch**. On a 16–24 GB card use the upstream config; no patch
needed.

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

## Versions tested

vllm 0.34.0, vllm-omni 0.34.0, torch 2.14.0+cu130, voxcpm 2.0.3, Python 3.12.

## 1. Install

```bash
uv venv ~/venvs/vllm-omni --python 3.12
uv pip install --python ~/venvs/vllm-omni "vllm==0.34.0" "vllm-omni==0.34.0" "voxcpm==2.0.3"
```

## 2. Patch: build the duplicate native model on the CPU

vLLM-Omni's VoxCPM2 talker builds vLLM's paged LM **and** a full native `VoxCPM` model on the
GPU, then deletes the native copy of the LM. The peak needs two copies of the 2B LM (> 8 GB).
The patch (`vllm_omni_8gb.patch`, opt-in via `VOXCPM2_CPU_STAGE=1`) builds the native model on
the CPU, drops its duplicate `base_lm` there, and only then moves the rest to the GPU.
`with torch.device("cpu")` is required because vLLM constructs models under a CUDA
default-device context.

```bash
cd ~/venvs/vllm-omni/lib/python3.12/site-packages
patch -p1 -b < /path/to/vllm_omni_8gb.patch     # -b keeps a .orig backup
```

Worth proposing upstream: it lowers peak load memory for every card size.

## 3. Config

Use `vllm_omni_voxcpm2_8gb.yaml` (next to this file on Hugging Face, or in `configs/` in the
[evaluation repo](https://github.com/aymanaboghonim/masry-speech-eval)). Its main settings:

```yaml
stages:
  - stage_id: 0
    max_num_seqs: 1
    gpu_memory_utilization: 0.95
    kv_cache_memory_bytes: 268435456   # 256 MiB (upstream: 6 GiB)
    max_model_len: 1024
    enforce_eager: true
    engine_extras:
      hf_overrides:
        voxcpm2_runtime_config:
          inference_timesteps: 10
          cfg_value: 1.5
          enable_unified_decode_graph: false   # its CUDA-graph pools cost VRAM
          enable_incremental_vae: false        # required when the unified graph is off
```

## 4. Serve

```bash
export VOXCPM2_CPU_STAGE=1 HF_HUB_OFFLINE=1
vllm serve /path/to/masry-speech-merged --omni --deploy-config vllm_omni_voxcpm2_8gb.yaml \
  --host 0.0.0.0 --port 8000
```

Close anything else using the GPU (video, an external display on the same GPU): the server
uses ~7 GB of the 8.

## 5. Request

```bash
HOST=$(hostname -I | awk '{print $1}')   # this machine's IP
REF=$(base64 -w0 ref.wav)
curl -s http://$HOST:8000/v1/audio/speech -H 'Content-Type: application/json' -d @- -o out.wav <<EOF
{"model": "/path/to/masry-speech-merged", "input": "، إزيك يا حبيبي، عامل إيه النهارده؟",
 "voice": "default", "response_format": "wav", "ref_audio": "data:audio/wav;base64,$REF"}
EOF
```

Streaming: add `"stream": true, "stream_format": "audio", "response_format": "pcm"`. Output is
48 kHz. Python client used for the evaluation: `scripts/vllm_omni_client.py`.

## WSL2 note: 127.0.0.1 does not reach the server with `networkingMode=mirrored`

With WSL2 mirrored networking, TCP connections to `127.0.0.1:8000` hang in SYN-SENT although
the server is listening, while an ordinary Python HTTP server on the same port works. No
firewall rule or kernel drop counter explains it; the likely cause is how mirrored mode handles
vLLM-Omni's SO_REUSEPORT listener (not confirmed). Workaround: `--host 0.0.0.0` and call the
machine's LAN IP (`hostname -I`). Native Linux and WSL NAT mode are not affected as far as we
know (not tested).

## What was and was not tested

- Tested: 175 sentences (everyday Egyptian, plain Arabic, code-switch), one voice prompt per
  item, 5 automatic metrics, paired tests vs PyTorch bf16; bf16 weights; batch size 1.
- Not tested: a larger listening test of vLLM-Omni output; bf16 on a larger card; concurrency/throughput;
  native Linux; the cause of the quality gain (vLLM-Omni uses its own sampler, a fixed seed,
  no `retry_badcase`, and its own VAE path, so the difference is not attributable to precision).

## Credits

- **Base model:** [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), by OpenBMB.
- **Egyptian LoRA:** [MLOpsMENA/Masry-Speech](https://huggingface.co/MLOpsMENA/Masry-Speech), by MLOpsMENA.
- **Community evaluation, merge, quantization and vLLM-Omni recipe:** Ayman Aboghonim, a member
  of the MLOpsMENA community ([masry-speech-eval](https://github.com/aymanaboghonim/masry-speech-eval)).
