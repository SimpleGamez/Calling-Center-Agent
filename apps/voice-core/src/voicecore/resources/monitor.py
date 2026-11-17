"""Live resource monitor: cheap periodic sampling, smoothing, and admission decisions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass

import psutil
import structlog

from .budget import ResourceBudget
from .hardware import _nvml, cgroup_memory_mb

log = structlog.get_logger(__name__)


@dataclass(slots=True)
class Sample:
    cpu_pct: float  # system-wide
    ram_available_mb: int  # system-wide
    proc_rss_mb: int  # this process
    proc_cpu_pct: float  # this process, % of one CPU * n (psutil semantics) / n -> normalised to machine
    vram_used_mb: int  # GPU 0, all processes
    vram_total_mb: int


def default_sampler() -> Callable[[], Sample]:
    proc = psutil.Process()
    psutil.cpu_percent(None)  # prime: first call returns 0
    proc.cpu_percent(None)
    nv = _nvml()
    handle = None
    if nv is not None:
        try:
            handle = nv.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            handle = None
    ncpu = psutil.cpu_count() or 1

    def sample() -> Sample:
        vm = psutil.virtual_memory()
        available = vm.available // 2**20
        climit, ccur = cgroup_memory_mb()
        if climit and ccur is not None:
            available = min(available, climit - ccur)
        used = total = 0
        if handle is not None:
            try:
                m = nv.nvmlDeviceGetMemoryInfo(handle)
                used, total = m.used // 2**20, m.total // 2**20
            except Exception:
                pass
        return Sample(
            cpu_pct=psutil.cpu_percent(None),
            ram_available_mb=available,
            proc_rss_mb=proc.memory_info().rss // 2**20,
            proc_cpu_pct=proc.cpu_percent(None) / ncpu,
            vram_used_mb=used,
            vram_total_mb=total,
        )

    return sample


class ResourceMonitor:
    """Samples every `interval_s` (default 2 s; one sample costs well under 1 ms).

    Pressure levels:
      ok       - below all limits
      high     - a limit is crossed: refuse new calls and new model loads; live calls continue
      critical - RAM headroom below half the reserve: also shed optional work (caches, prefetch)
    """

    def __init__(
        self,
        budget: ResourceBudget,
        sampler: Callable[[], Sample] | None = None,
        interval_s: float = 2.0,
        alpha: float = 0.5,
    ) -> None:
        self.budget = budget
        self._sampler = sampler or default_sampler()
        self.interval_s = interval_s
        self.alpha = alpha
        self.cpu_ema: float | None = None
        self.last: Sample | None = None
        self._task: asyncio.Task | None = None
        self._listeners: list[Callable[[str], None]] = []
        self.level = "ok"

    # ------------------------------------------------------------------ sampling
    def poll(self) -> Sample:
        s = self._sampler()
        self.cpu_ema = s.cpu_pct if self.cpu_ema is None else self.alpha * s.cpu_pct + (1 - self.alpha) * self.cpu_ema
        self.last = s
        new_level = self._level(s)
        if new_level != self.level:
            log.warning("resources.pressure", level=new_level, previous=self.level, **self.status()["sample"])
            self.level = new_level
            for cb in self._listeners:
                cb(new_level)
        return s

    def on_pressure_change(self, cb: Callable[[str], None]) -> None:
        self._listeners.append(cb)

    def _level(self, s: Sample) -> str:
        b = self.budget
        if s.ram_available_mb < b.ram_min_available_mb / 2:
            return "critical"
        reasons = self._reasons(s)
        return "high" if reasons else "ok"

    def _reasons(self, s: Sample) -> list[str]:
        b = self.budget
        r = []
        if (self.cpu_ema or 0) > b.cpu_limit_pct:
            r.append(f"cpu {self.cpu_ema:.0f}% > {b.cpu_limit_pct:.0f}%")
        if s.ram_available_mb < b.ram_min_available_mb:
            r.append(f"ram available {s.ram_available_mb} MB < {b.ram_min_available_mb} MB")
        if s.vram_total_mb and s.vram_used_mb > s.vram_total_mb * (1 - b.reserve_vram):
            r.append(f"vram {s.vram_used_mb} MB > {int(s.vram_total_mb * (1 - b.reserve_vram))} MB")
        return r

    async def _run(self) -> None:
        while True:
            try:
                self.poll()
            except Exception:
                log.exception("resources.sample_failed")
            await asyncio.sleep(self.interval_s)

    def start(self) -> None:
        if self._task is None:
            self.poll()
            self._task = asyncio.create_task(self._run(), name="resource-monitor")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    # ------------------------------------------------------------------ decisions
    def admit_call(self) -> tuple[bool, str]:
        s = self.last or self.poll()
        reasons = self._reasons(s)
        return (not reasons, "; ".join(reasons))

    def can_allocate(self, ram_mb: int = 0, vram_mb: int = 0) -> tuple[bool, str]:
        """Check before loading a model or a large cache."""
        s = self.poll()
        b = self.budget
        if ram_mb and s.ram_available_mb - ram_mb < b.ram_min_available_mb:
            return False, f"loading {ram_mb} MB would leave {s.ram_available_mb - ram_mb} MB < {b.ram_min_available_mb} MB free"
        if vram_mb and s.vram_total_mb:
            limit = int(s.vram_total_mb * (1 - b.reserve_vram))
            if s.vram_used_mb + vram_mb > limit:
                return False, f"loading {vram_mb} MB VRAM would exceed {limit} MB"
        return True, ""

    def status(self) -> dict:
        s = self.last
        return {
            "level": self.level,
            "budget": self.budget.summary(),
            "sample": {} if s is None else {**asdict(s), "cpu_ema_pct": round(self.cpu_ema or 0, 1)},
        }
