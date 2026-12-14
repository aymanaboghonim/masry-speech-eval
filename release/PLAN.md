# Release plan for ready-to-run Masry-Speech variants (draft, nothing published)

> **Published (2026-12-14):** https://huggingface.co/MLOpsMENA/Masry-Speech-merged and
> https://huggingface.co/MLOpsMENA/Masry-Speech-merged-int8 (gated like Masry-Speech). No fp8 repo:
> vLLM-Omni 0.34.0 quantizes no layer of this model (see docs/results_quant.md).

## Precondition

**Ask MLOpsMENA first.** The LoRA is Apache-2.0, so a merged derivative is legally allowed,
but it is gated and theirs: publish merged/int8 weights only with their agreement, ideally
under their org or co-credited. The first step is a PR to their model card (results summary,
quick-start, link to the evaluation repo); the weights can follow.

## Proposed Hugging Face repos

| Proposed repo | Contents | Size | Notes |
|---|---|---|---|
| `MLOpsMENA/Masry-Speech-merged` | `model.safetensors` (merged bf16), `audiovae.pth`, `config.json`, tokenizer files, `README.md` (= `README_merged_bf16.md`), `merge_report.json` | ~4.7 GB | Plain VoxCPM2 layout: works with `voxcpm`, vLLM-Omni, other runtimes |
| int8: no separate weights (recommended) | Card section + 5-line snippet quantizing the merged model at load (`README_int8.md`) | 0 | Avoids pickled torchao `.pt` files tied to one torchao version |
| `MLOpsMENA/Masry-Speech-int8` (optional) | torchao int8 state dict (2.82 GB) or safetensors export if torchao supports it for these tensor subclasses | ~2.8 GB | Only if users with 4 GB cards need to skip the bf16 download |
| vLLM-Omni recipe | `HOWTO_vllm_omni_8GB.md`, `vllm_omni_8gb.patch`, 8 GB deploy yaml, in the merged repo under `vllm-omni/` | KBs | Also propose the patch upstream to vLLM-Omni |
| Evaluation repo (GitHub) | Code, results, docs | small | Stays private until community review |

Not offered: int4 (all metrics significantly worse), GGUF (llama.cpp does not support VoxCPM2's
LM + DiT + AudioVAE architecture).

## Local artifacts ready now (not in git)

- `artifacts/merged/masry-bf16/` (4.7 GB; sha256 of weights in `README_merged_bf16.md`)
- `artifacts/quant_sd/int8_torchao.pt` (2.82 GB), `bf16.pt`, `int4_torchao.pt` (test artifacts)

## Undecided

1. Names of the repos. (Decided 2026-12-14: publish under the MLOpsMENA org; the uploader
   account and the cards' Credits section credit Ayman Aboghonim for the evaluation, merge and
   quantization.)
2. Ship int8 as weights, or only as a load-time snippet?
3. Gate the merged repo like the original (same responsible-use agreement)?
4. Include the vLLM-Omni patch in the model repo, or only upstream + the evaluation repo?
5. Default voice prompt: ship one reference clip (licensed, consenting speaker) or none?
6. Who reviews the cards' Egyptian-Arabic example text and the known-issues wording.
7. When the evaluation repo goes public (after the community review; history squash for the
   owner's name, see `docs/PUBLIC_RELEASE_CHECKLIST.md`).
8. Listening test of vLLM-Omni vs PyTorch bf16 output: done with 6 raters passing the attention
   checks (4 native adults: CMOS +0.04 [−0.27, +0.35]; all 6: −0.08 [−0.39, +0.22]); no audible
   difference; indicative. More raters can be added when their codes arrive.
