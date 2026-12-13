"""Blind listening-test server (stdlib only, no GPU).

    python3 listening_test/server.py [--port 8765] [--host 127.0.0.1]

Run from the repository root (or from an exported bundle's root). The page never sees
system names or file names: each rater session gets random opaque tokens for every clip,
and the token -> file map stays in results/listening/sessions/<rater>.json. Every answer is
appended to results/listening/<rater>_<started>.jsonl immediately, so closing the page loses
nothing; reopening with the same rater name resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import secrets
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = HERE / "plan.json"
OUT = ROOT / "results" / "listening"
SESS = OUT / "sessions"
SECTION_ORDER = ["cmos", "codeswitch", "numbers", "own_voice"]
_lock = threading.Lock()


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:40].strip("_")
    return s or "rater"


def load_plan() -> dict:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    own = HERE / "plan_own_voice.json"
    if own.exists():
        extra = json.loads(own.read_text(encoding="utf-8"))
        plan["trials"] = plan["trials"] + extra["trials"]
        plan.setdefault("extra_audio_dirs", []).append(extra["audio_dir"])
    return plan


def audio_path(plan: dict, system: str, item: str) -> Path:
    for d in [plan["audio_dir"], *plan.get("extra_audio_dirs", [])]:
        p = ROOT / d / f"{system}__{item}.wav"
        if p.exists():
            return p
    raise FileNotFoundError(f"{system}/{item}")


def _key(t: dict) -> tuple:
    return (t["kind"], t["item"], tuple(sorted(t["systems"])), t.get("comparison"))


def _add_trials(sess: dict, plan_trials: list[dict], rng: random.Random) -> int:
    """Append plan trials missing from the session, section by section, at the END.

    Existing trials keep their order, sides and tokens, so a section added later (own voice)
    never reshuffles or loses answers already given.
    """
    have = {_key(t) for t in sess["trials"]}
    by_kind: dict[str, list[dict]] = {}
    for t in plan_trials:
        if _key(t) not in have:
            by_kind.setdefault(t["kind"], []).append(dict(t))
    n = 0
    for kind in SECTION_ORDER:
        block = by_kind.get(kind, [])
        rng.shuffle(block)
        for t in block:
            systems = list(t["systems"])
            if kind == "cmos":
                rng.shuffle(systems)  # A/B side
            t["sides"] = systems
            t["tid"] = secrets.token_hex(6)
            t["tokens"] = []
            for s in systems:
                tok = secrets.token_urlsafe(12)
                sess["tokens"][tok] = [s, t["item"]]
                t["tokens"].append(tok)
            sess["trials"].append(t)
            n += 1
    return n


def new_session(rater: str) -> dict:
    plan = load_plan()
    seed = secrets.randbits(32)
    sess = {"trials": [], "tokens": {}}
    _add_trials(sess, plan["trials"], random.Random(seed))
    trials, tokens = sess["trials"], sess["tokens"]
    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return {
        "rater": rater,
        "seed": seed,
        "started": started,
        "answers_file": f"{slug(rater)}_{started}.jsonl",
        "plan_seed": plan["seed"],
        "trials": trials,
        "tokens": tokens,
    }


def get_session(rater: str) -> dict:
    p = SESS / f"{slug(rater)}.json"
    with _lock:
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8"))
            rng = random.Random(s["seed"] + len(s["trials"]))
            if not _add_trials(s, load_plan()["trials"], rng):
                return s
        else:
            SESS.mkdir(parents=True, exist_ok=True)
            s = new_session(rater)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return s


def answered(sess: dict) -> set[str]:
    p = OUT / sess["answers_file"]
    if not p.exists():
        return set()
    return {json.loads(line)["tid"] for line in p.read_text(encoding="utf-8").splitlines() if line}


def public_trials(sess: dict) -> list[dict]:
    return [
        {"tid": t["tid"], "kind": t["kind"], "text": t["text"], "clips": t["tokens"]}
        for t in sess["trials"]
    ]


class Handler(BaseHTTPRequestHandler):
    server_version = "listening-test"

    def log_message(self, fmt, *args):  # quieter log, no query strings
        pass

    def _json(self, obj, code=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        m = re.fullmatch(r"/audio/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)", self.path)
        if m:
            rater_slug, tok = m.groups()
            p = SESS / f"{rater_slug}.json"
            if not p.exists():
                return self._json({"error": "no session"}, HTTPStatus.NOT_FOUND)
            sess = json.loads(p.read_text(encoding="utf-8"))
            if tok not in sess["tokens"]:
                return self._json({"error": "unknown clip"}, HTTPStatus.NOT_FOUND)
            system, item = sess["tokens"][tok]
            data = audio_path(load_plan(), system, item).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        try:
            req = self._body()
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, HTTPStatus.BAD_REQUEST)
        rater = str(req.get("rater", "")).strip()
        if not rater:
            return self._json({"error": "rater name required"}, HTTPStatus.BAD_REQUEST)
        sess = get_session(rater)
        if self.path == "/api/session":
            return self._json(
                {
                    "rater_slug": slug(rater),
                    "trials": public_trials(sess),
                    "answered": sorted(answered(sess)),
                }
            )
        if self.path == "/api/answer":
            tid = req.get("tid")
            t = next((t for t in sess["trials"] if t["tid"] == tid), None)
            if t is None:
                return self._json({"error": "unknown trial"}, HTTPStatus.BAD_REQUEST)
            rec = {
                "rater": rater,
                "session_seed": sess["seed"],
                "plan_seed": sess["plan_seed"],
                "tid": tid,
                "kind": t["kind"],
                "comparison": t.get("comparison"),
                "block": t["block"],
                "item": t["item"],
                "sides": t["sides"],
                "answer": req.get("answer"),
                "listen_counts": req.get("listen_counts"),
                "seconds_on_trial": req.get("seconds_on_trial"),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with _lock:
                OUT.mkdir(parents=True, exist_ok=True)
                with (OUT / sess["answers_file"]).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return self._json({"ok": True})
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"listening test on http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
