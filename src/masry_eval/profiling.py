"""GPU memory / latency measurement helpers."""

from __future__ import annotations

import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass

MIB = 1024**2


def nvidia_smi_used_mib(index: int = 0) -> int | None:
    """Device-wide used memory (all processes, incl. the display) as nvidia-smi reports it."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                f"-i={index}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return None


@dataclass
class GpuSnapshot:
    torch_allocated_mib: float
    torch_reserved_mib: float
    torch_max_allocated_mib: float
    torch_max_reserved_mib: float
    device_used_mib: int | None
    device_total_mib: float

    def to_dict(self) -> dict:
        return asdict(self)


def gpu_snapshot() -> GpuSnapshot:
    import torch

    return GpuSnapshot(
        torch_allocated_mib=torch.cuda.memory_allocated() / MIB,
        torch_reserved_mib=torch.cuda.memory_reserved() / MIB,
        torch_max_allocated_mib=torch.cuda.max_memory_allocated() / MIB,
        torch_max_reserved_mib=torch.cuda.max_memory_reserved() / MIB,
        device_used_mib=nvidia_smi_used_mib(),
        device_total_mib=torch.cuda.get_device_properties(0).total_memory / MIB,
    )


@contextmanager
def cuda_timer():
    """Wall-clock timer that synchronizes CUDA on both ends. Yields a dict with ``seconds``."""
    import torch

    result: dict[str, float] = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        torch.cuda.synchronize()
        result["seconds"] = time.perf_counter() - t0


def rtf(wall_seconds: float, audio_seconds: float) -> float | None:
    """Real-time factor = processing time / audio duration.

    Lower is better; < 1 means faster than real time.
    """
    return wall_seconds / audio_seconds if audio_seconds > 0 else None
