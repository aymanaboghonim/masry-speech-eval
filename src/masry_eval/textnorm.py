"""Arabic text normalization for ASR-based intelligibility scoring.

Applied identically to references and ASR hypotheses before CER/WER. Follows the Open
Universal Arabic ASR Leaderboard normalizer (arXiv:2412.13788, eval.py) and adds three
widely used Egyptian-spelling unifications that the leaderboard omits but Habibi-TTS's
``normalize_arabic_text`` performs: ى->ي, ة->ه, tatweel removal. Latin script (code-switched
English) is kept and lower-cased.

Steps, in order:
 1. Unicode NFKC; lower-case Latin.
 2. Remove diacritics (U+064B-U+0652, U+0670) and tatweel (U+0640).
 3. Letters: آأإٱ->ا, ؤ->و, ئ->ي, ى->ي, ة->ه, پ->ب, ڤ->ف, گ->ك, delete ء.
 4. Eastern Arabic-Indic and Persian digits -> ASCII digits.
 5. Replace every non-letter, non-digit character (punctuation incl. ، ؛ ؟ « », symbols)
    with a space.
 6. Attach a detached conjunction و to the next word ("و قال" -> "وقال").
 7. Collapse whitespace.
"""

from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile("[ً-ْٰـ]")
_LETTERS = str.maketrans(
    {
        "آ": "ا",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "ئ": "ي",
        "ى": "ي",
        "ة": "ه",
        "پ": "ب",
        "ڤ": "ف",
        "گ": "ك",
        "ء": "",
    }
)
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NON_WORD = re.compile(r"[^\w]|_", re.UNICODE)
_DETACHED_WAW = re.compile(r"(^|\s)و\s+")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _DIACRITICS.sub("", t)
    t = t.translate(_LETTERS).translate(_DIGITS)
    t = _NON_WORD.sub(" ", t)
    t = _DETACHED_WAW.sub(r"\1و", t)
    return _SPACES.sub(" ", t).strip()


_LATIN_TOKEN = re.compile(r"[a-z][a-z0-9+#.\-]*", re.IGNORECASE)


def latin_tokens(text: str) -> list[str]:
    """Code-switched (Latin-script) tokens of a reference, lower-cased."""
    return [m.group(0).lower().strip(".-") for m in _LATIN_TOKEN.finditer(text)]
