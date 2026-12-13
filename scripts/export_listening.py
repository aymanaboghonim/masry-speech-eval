"""Package the blind listening test as a zip for other raters (CPU only).

    uv run python scripts/export_listening.py [--out results/listening_test_bundle.zip]

The bundle needs only Python 3 (standard library): unzip, run
`python3 listening_test/server.py`, open http://localhost:8765, then send back the
`results/listening/<name>_*.jsonl` file. Audio file names inside the bundle reveal the
system (they are needed server-side); raters are asked not to browse the folder.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

README = """اختبار استماع — تعليمات
=======================

١) لازم يكون عندك Python 3 (أي نسخة حديثة، من غير أي مكتبات إضافية).
٢) فك الضغط، وافتح terminal جوه الفولدر، وشغّل:
       python3 listening_test/server.py
   (على ويندوز ممكن تكون: py listening_test\\server.py)
٣) افتح المتصفح على: http://localhost:8765
٤) اكتب اسمك وابدأ. الاختبار حوالي ٣٠ دقيقة، ويُفضّل بسماعات.
   لو قفلت الصفحة، افتحها تاني واكتب نفس الاسم وهتكمل من مكانك.
٥) لما تخلص، ابعت الملف اللي اسمه بيبدأ باسمك من فولدر results/listening/ (امتداده .jsonl).

من فضلك ما تفتحش فولدر الصوتيات أو ملفات plan: أسماء الأنظمة فيها، والاختبار لازم يكون أعمى.

Listening test: unzip, run `python3 listening_test/server.py`, open http://localhost:8765,
and send back results/listening/<your name>_*.jsonl. Please do not open the audio folder.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/listening_test_bundle.zip")
    a = ap.parse_args()
    plan = json.loads(Path("listening_test/plan.json").read_text(encoding="utf-8"))
    files = [
        Path("listening_test/server.py"),
        Path("listening_test/index.html"),
        Path("listening_test/plan.json"),
    ]
    own = Path("listening_test/plan_own_voice.json")
    audio_dirs = [plan["audio_dir"]]
    if own.exists():
        files.append(own)
        audio_dirs.append(json.loads(own.read_text(encoding="utf-8"))["audio_dir"])
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README_rater.txt", README)
        for f in files:
            z.write(f, f.as_posix())
        for d in audio_dirs:
            for w in sorted(Path(d).glob("*.wav")):
                z.write(w, w.as_posix())
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
