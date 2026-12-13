# Prompt given to the independent sentence-writing agent (2026-12-13)

Recorded verbatim. The agent was a fresh general-purpose agent with no conversation context.
The examples in the prompt (e.g. ٣.٥٪) were chosen by the evaluator to define **coverage**, not
wording. The agent produced the YAML in one pass, and the output was used without edits
(`data/testset/handwritten.yaml`).

---

Write a set of natural Egyptian colloquial Arabic (عامية مصرية) sentences, as real Egyptians speak and write in chat, in four groups. Do not use any tools; just write the output. Output ONLY valid YAML, no commentary.

Groups:
1. `codeswitch` (40 items): everyday Egyptian sentences from tech/office/startup/university life that naturally mix English words or terms written in Latin script (e.g. meeting, deadline, deploy, dataset, feedback, laptop, API names, product names). Vary position of the English (start/middle/end), number of English words (1 to 5), and topics. Avoid repeating the same English word more than twice overall. 5–20 words each.
2. `normalization` (40 items): Egyptian sentences that contain written numbers and symbols: percentages (incl. decimals like ٣.٥٪ or 12.5%), cardinals (small and large, e.g. 1,250,000), ordinals, dates (several formats: 15/3/2026, ٣ مارس ٢٠٢٦), times (3:30, ١٠:١٥ مساءً), money in EGP (جنيه, ج.م, EGP), phone numbers (Egyptian mobile 11 digits), units (كم، كجم، GB), ranges (10-15), and both Eastern Arabic (٠-٩) and Western digits. For each item give `text` and `spoken`: a list of ALL plausible ways an Egyptian would actually say it aloud in colloquial (at least 1, up to 4 variants), fully written out in Arabic words. Also give `category`.
3. `robustness` (30 items): 6 long paragraphs (60–120 words each, natural Egyptian narration), 6 tongue-twister or repetitive sentences, 6 very short utterances (1–3 words), 6 questions/exclamations with strong intonation, 6 sentences with no punctuation at all.
4. Give each item an `id` like cs_01, norm_01, rob_01, and for robustness a `type`.

Be careful: authentic Egyptian dialect, not MSA; correct spelling as commonly written online.

---
