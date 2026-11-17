"""Hardware detection. Imports nothing heavy (no numpy/torch) so it can run before
thread-count environment variables are applied."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field

import psutil


@dataclass(slots=True)
class GpuInfo:
    index: int
    name: str
    vram_total_mb: int


@dataclass(slots=True)
class HardwareInfo:
    cpu_logical: int
    cpu_physical: int
    ram_total_mb: int
    gpus: list[GpuInfo] = field(default_factory=list)
    os: str = ""

    @property
    def vram_total_mb(self) -> int:
        return self.gpus[0].vram_total_mb if self.gpus else 0


def _nvml():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None


def detect_gpus() -> list[GpuInfo]:
    nv = _nvml()
    if nv is None:
        return []
    out = []
    try:
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            name = nv.nvmlDeviceGetName(h)
            name = name.decode() if isinstance(name, bytes) else str(name)
            out.append(GpuInfo(i, name, nv.nvmlDeviceGetMemoryInfo(h).total // 2**20))
    except Exception:
        return out
    return out


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="ascii") as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_memory_mb() -> tuple[int | None, int | None]:
    """(limit, current) in MB when running under a cgroup memory limit (Docker/k8s), else (None, None)."""
    for lim_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),  # cgroup v2
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),  # v1
    ):
        lim = _read(lim_p)
        if lim and lim.isdigit():
            limit = int(lim) // 2**20
            if limit >= psutil.virtual_memory().total // 2**20:
                return None, None  # "unlimited" sentinel values
            cur = _read(cur_p)
            return limit, (int(cur) // 2**20 if cur and cur.isdigit() else None)
    return None, None


def cgroup_cpus() -> float | None:
    """CPU quota in cores under cgroup v2 `cpu.max` (e.g. docker --cpus), else None."""
    raw = _read("/sys/fs/cgroup/cpu.max")
    if not raw:
        return None
    quota, _, period = raw.partition(" ")
    if quota == "max" or not quota.isdigit() or not period.isdigit():
        return None
    return int(quota) / int(period)


def detect() -> HardwareInfo:
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        logical = min(logical, len(os.sched_getaffinity(0)))
    quota = cgroup_cpus()
    if quota:
        logical = max(1, min(logical, int(quota)))
    ram = psutil.virtual_memory().total // 2**20
    climit, _ = cgroup_memory_mb()
    if climit:
        ram = min(ram, climit)
    return HardwareInfo(
        cpu_logical=logical,
        cpu_physical=psutil.cpu_count(logical=False) or 1,
        ram_total_mb=ram,
        gpus=detect_gpus(),
        os=platform.system().lower(),
    )


def pick_profile(hw: HardwareInfo) -> str:
    """Map detected hardware to a config profile in config/profiles/."""
    vram = hw.vram_total_mb
    if vram >= 12_000:
        return "gpu-16gb"
    if vram >= 3_500:
        return "gpu-4gb"
    return "cpu"
