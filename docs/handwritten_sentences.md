# Handwritten test sentences: pending native review by Ayman

Source of truth: [`data/testset/handwritten.yaml`](../data/testset/handwritten.yaml) (`reviewed: false`).

| Block | Count | Purpose | What to check when reviewing |
|---|---|---|---|
| `codeswitch` | 40 | Egyptian + English terms (Latin script) | Natural Egyptian phrasing? Would a Cairene engineer say it this way? `en_tokens` list correct? |
| `normalization` | 40 | numbers, %, dates, times, EGP, phone, units, mixed | The `spoken` column: is it how Egyptians actually read it (e.g. `تلتمية وخمسين`, `تسعة إلا ربع`)? Several readings may be valid; note alternatives. |
| `robustness` | 30 | long paragraphs, repetition, tongue twisters, very short, prosody, MSA mix, English-only, diacritics, plus cloning stress (2–4 s refs, 10 dB noisy refs, cross-gender) | Texts sensible? Anything culturally off? |

How to review: edit the YAML directly (or reply with corrections), then set `reviewed: true` and bump
`version`. Results computed before that are marked provisional.

Known judgment calls to confirm:
- `nm04` `3.5%` → "تلاتة ونص في المية" vs "تلاتة فاصلة خمسة".
- `nm16` dates in `d/m/yyyy` → digit-by-digit vs "أول يناير ألفين".
- `nm29` `99.99 دولار` → may be read "تسعة وتسعين وتسعة وتسعين سنت".
- `nm38`/`nm39` English/technical numerals: there is no single "correct" reading.
- The card's example `٨٥٪ → خمسة وتمانين فالمية` uses `فالمية`; we write `في المية`. CER should
  normalize both spellings (handled in the scoring normalizer).
