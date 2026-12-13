"""Flag test-set texts that are not clean, well-formed sentences (CPU only).

    uv run python scripts/flag_text_quality.py

Used for a sensitivity analysis: items are flagged, never dropped silently. Writes
results/text_quality_flags.csv (one row per item, a column per flag) and prints counts.
The Habibi EGY items are verbatim transcripts of spontaneous broadcast speech (fillers,
cut-off words, inconsistent spelling); FLEURS is read MSA; the blind sets were written for
this evaluation by a separate agent.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

MANIFEST = Path("data/testset/manifest.jsonl")
OUT = Path("results/text_quality_flags.csv")

FILLER = re.compile(r"(?<!\w)(آ{2,}|ا{3,}|اا+ه|إمم+|امم+|ممم+|ااه+|إه+|اه{2,})(?!\w)")
# tatweel/hyphen-ended fragments ("تنـ", "بـ بالروح"); the code-switch convention "الـ X"
# (article + tatweel before an English word) is correct spelling and not flagged.
CUT = re.compile(
    r"(?<!\w)(?!(?:[وفبلك]?ال|لل|[وف]?بال|[وف]?لل)ـ)(\w+)[ـ\-]+(?=\s|$)(?!\s*[0-9٠-٩A-Za-z\"])"
)
REPEAT = re.compile(r"(?<!\w)(\w+)\s+\1(?!\w)")
WORD = re.compile(r"\w+")
MSA_MARKERS = re.compile(
    r"(?<!\w)(سوف|الذي|التي|الذين|لقد|إنّ|ليس|هذا|هذه|ذلك|تلك|حيث|كان قد)(?!\w)"
)
EGY_MARKERS = re.compile(
    r"(?<!\w)(ده|دي|دول|مش|إيه|ايه|ليه|فين|عشان|علشان|كده|بتاع|بتاعة|اللي|دلوقتي|هو|احنا|إحنا)(?!\w)"
)


def flags(it: dict) -> dict:
    t = it["text"].strip()
    words = WORD.findall(t)
    f = {
        "filler": bool(FILLER.search(t)),
        "cut_word": bool(CUT.search(t)),
        "repeated_word": bool(REPEAT.search(t)),
        "very_short": len(words) < 4,
        "very_long": len(words) > 45,
        "msa_register": len(MSA_MARKERS.findall(t)) >= 2 and not EGY_MARKERS.search(t),
    }
    # Spontaneous-transcript fragments: start or end inside a clause (lowercase-like heuristic
    # for Arabic is impossible; use common dangling conjunctions/prepositions at the edges).
    f["dangling_edge"] = bool(
        re.search(r"(?<!\w)(و|ف|بس|يعني|إن|ان|اللي|في|من|على|عشان)\s*[.،,]?\s*$", t)
        or re.match(r"^\s*(و|ف|بس|يعني)\s", t)
        and it["source"] == "habibi_egy"
    )
    return f


def main() -> None:
    items = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]
    rows = []
    for it in items:
        f = flags(it)
        # the robustness set intentionally contains tongue twisters/repetition/no punctuation
        if it["source"] == "blind_robustness":
            f["repeated_word"] = f["repeated_word"] and it.get("type") not in (
                "repetitive",
                "tongue_twister",
            )
            f["very_long"] = f["very_long"] and it.get("type") != "long_paragraph"
            f["very_short"] = f["very_short"] and it.get("type") != "short"
        rows.append(
            {
                "id": it["id"],
                "source": it["source"],
                **f,
                "flagged": any(f.values()),
                "text": it["text"],
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = Counter(r["source"] for r in rows)
    fl = Counter(r["source"] for r in rows if r["flagged"])
    for s in by:
        kinds = Counter(
            k
            for r in rows
            if r["source"] == s and r["flagged"]
            for k, v in r.items()
            if v is True and k != "flagged"
        )
        print(f"{s:22s} flagged {fl[s]:3d}/{by[s]:3d}  {dict(kinds)}")


if __name__ == "__main__":
    main()
