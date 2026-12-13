"""Drop the guest page cache held by model/data files (no root needed).

Under WSL2 the Linux page cache is backed by Windows commit; after a stage has read
several GB of checkpoints and audio, that cache stays resident and the next stage's model
load can exhaust the host (docs/setup_audit.md). ``echo 1 > /proc/sys/vm/drop_caches`` needs
root, but ``posix_fadvise(POSIX_FADV_DONTNEED)`` on files we can open does the same for
those files' unmapped pages. Only evicts clean cache; never modifies or deletes anything.

    python scripts/drop_page_cache.py [DIR ...]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HOME = Path.home()
DEFAULT_DIRS = [
    HOME / ".cache" / "huggingface",
    HOME / ".cache" / "s3prl",
    HOME / ".cache" / "torch",
    HOME / ".cache" / "uv",
    HOME / ".torchmetrics",
    Path("data"),
    Path("results"),
    Path(".venv"),
    Path(".venv-eval"),
]


def drop(paths) -> int:
    n = 0
    for root in paths:
        root = Path(root)
        if not root.exists():
            continue
        for dirpath, _, files in os.walk(root, followlinks=False):
            for f in files:
                p = os.path.join(dirpath, f)
                try:
                    if os.path.islink(p) or os.path.getsize(p) < 64 << 10:
                        continue
                    fd = os.open(p, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    n += 1
                finally:
                    os.close(fd)
    return n


def cached_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("Cached:"):
            return int(line.split()[1]) // 1024
    return -1


if __name__ == "__main__":
    before = cached_mib()
    n = drop(sys.argv[1:] or DEFAULT_DIRS)
    print(f"drop_page_cache: {n} files, page cache {before} -> {cached_mib()} MiB")
