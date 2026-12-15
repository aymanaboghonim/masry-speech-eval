# Review by a fresh-context agent (2026-12-13)

**Who reviewed it:** a reviewer agent with no prior context. It was given only this
repository at commit `6284e11`, read-only access, and CPU-only checks.

**What it was asked to audit:**
- the scoring code and the Arabic normalizer;
- the metric definitions;
- data splits and leakage;
- seeds and reproducibility;
- whether `docs/results.md` is supported by the CSVs.

**Checked and found fine:**
- the Holm, bootstrap and paired-test code;
- no duplicate or missing score rows;
- the 10 reference speakers are disjoint from the target speakers, and no prompt is a target
  utterance;
- the per-item seeds are deterministic;
- the headline numbers match the CSVs.

Findings and what was done about each one:

| # | Severity | Finding | Resolution |
|---|---|---|---|
| 1 | major | "Arabic-only CER" removed English words from the reference but not their Arabic-script transliterations from the ASR hypothesis, so it came out *higher* than plain CER. | **Fixed:** the metric is withdrawn from `scripts/aggregate.py` and from the results. Code-switching is now reported as not measurable with ASR here (results item 4, limitations). |
| 2 | major | The unintelligible-rate headline (CER > 0.5) was dominated by code-switch and normalization items, where the ASR reference is unreliable. | **Fixed:** new `common_clean` group (Habibi + FLEURS + robustness, n = 170). The headline table and claims now use it. The base-vs-Masry difference holds: 4.7% → 0.6%, Holm p = 0.025. |
| 3 | major | The CER cap, the `common` group and the normalization pass threshold were added in the same commit as the results, and methodology.md still described exact match. | **Disclosed:** methodology.md now describes the current criteria and marks them *post-hoc*. results.md marks them too. Number-span scoring is listed as future work. |
| 4 | major | Masry's training data is undocumented, so contamination of the Habibi/FLEURS blocks cannot be excluded. Habibi-TTS train/test speaker overlap is unverified, and speaker id 0 may be a placeholder. | **Disclosed:** a new "Training data and contamination (open)" section in limitations.md. The card says only "300+ hours". The blind blocks are contamination-free by construction. This was also found: the card's Egyptian text normalizer is not published, so the normalization block tests raw digits. |
| 5 | major | Claims in results.md not supported by the CSVs: SIM "p < 1e-4 except robustness" (false for normalization), one p-value (0.032 vs 0.038), the omitted Masry-vs-Habibi difference on the withdrawn metric, and a conclusion drawn from n = 2. | **Fixed:** results.md was rewritten from the regenerated CSVs, with per-block SIM p-values stated. The n = 2 claim was removed. |
| 6 | major | Provenance: `_run.json` is overwritten on resume and records a dirty tree. The Habibi checkpoint was unpinned. The SIM checkpoint sha256 was only in a comment and could silently fall back to another model. UTMOSv2 was unpinned. | **Partly fixed:** Habibi-TTS pinned to `3ad11a15` (the revision that was `main` at generation time). The SIM sha256 is now verified at load, and the fallback needs an explicit `SIM_ALLOW_FALLBACK=1`. The rest is disclosed in limitations.md. Generation was not re-run. |
| 7 | minor | Append-only score files deduplicate on id only, so a regenerated item could keep a stale score. | **Fixed (guard):** `aggregate.py` now fails on duplicate (system, id) score rows. The current files are clean. Rescoring changed wavs is not automatic; this is documented. |
| 8 | minor | The Holm family was padded with redundant tests (uncapped = capped, RTF, durations), there was no correction across groups, and Wilcoxon was used for binary metrics. | **Fixed/disclosed:** the Holm family now covers the 11 primary metrics only; uncapped CERs are not tested. The headline uses only `common_clean`/`common`, and per-block results are labelled exploratory. Wilcoxon-vs-McNemar is noted in methodology.md. |
| 9 | minor | Normalizer quirks: digits in 6 non-normalization references are not expanded, and a stray `ال` remains from `الـ`. | **Disclosed** (limitations.md). The rules are symmetric, so they favour no system. |
| 10 | minor | Pooled-median duration outliers, English recall mostly measuring Whisper's script choice, wav2vec2 20 s windows, and asymmetric `retry_badcase`. | **Disclosed** (limitations.md, results.md caveats). |

## Not changed, with reasons

- **Number-span scoring of the normalization block** (#3) needs an alignment step that
  extracts the spoken span of each number. That is a new metric, not a fix, so it is left as
  future work.
- **Per-item provenance and rescoring on audio change** (#6, #7) would require regenerating
  and rescoring everything. The guards and disclosures above cover the current results.
- **Speaker-clustered bootstrap** (a matter of taste) is noted as a caveat.
