"""Shared benchmark plumbing: headroom guard, peak-usage tracking, result files.

Importing this module FIRST applies the same CPU/thread limits as the live server
(20% headroom by default, see D-007), so benchmarks never take the whole machine.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import threading
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "voice-core" / "src"))

from voicecore.resources import (  # noqa: E402
    ResourceBudget,
    ResourceMonitor,
    apply_cpu_affinity,
    apply_thread_env,
    detect,
    pick_profile,
)

HW = detect()
BUDGET = ResourceBudget.from_hardware(
    HW,
    float(os.environ.get("VC_RESERVE_CPU", 0.20)),
    float(os.environ.get("VC_RESERVE_RAM", 0.20)),
    float(os.environ.get("VC_RESERVE_VRAM", 0.20)),
)
apply_thread_env(BUDGET)
PINNED = apply_cpu_affinity(BUDGET)
MONITOR = ResourceMonitor(BUDGET)
THREADS = BUDGET.native_threads

MODELS = ROOT / "models"
RESULTS = ROOT / "bench" / "results"


class Skip(Exception):
    """Raised when running a benchmark would break the headroom reserve."""


def need(label: str, ram_mb: int = 0, vram_mb: int = 0) -> None:
    ok, why = MONITOR.can_allocate(ram_mb=ram_mb, vram_mb=vram_mb)
    if not ok:
        raise Skip(f"{label}: {why}")


import psutil  # noqa: E402

try:
    import pynvml

    pynvml.nvmlInit()
    _GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # no NVIDIA GPU / driver
    pynvml = None
    _GPU = None


def vram_used_mb() -> int:
    if _GPU is None:
        return 0
    return pynvml.nvmlDeviceGetMemoryInfo(_GPU).used // 2**20


class PeakTracker:
    """Samples RSS of this process tree (+ extra pids), system available RAM, GPU memory and
    machine CPU every 100 ms."""

    def __init__(self, extra_pids: list[int] | None = None) -> None:
        self.extra = extra_pids or []
        self.rss_peak = 0
        self.vram_peak = 0
        self.vram_base = vram_used_mb()
        self.avail_min = psutil.virtual_memory().available // 2**20
        self.cpu_samples: list[float] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _procs(self):
        me = psutil.Process()
        procs = [me, *me.children(recursive=True)]
        for pid in self.extra:
            try:
                p = psutil.Process(pid)
                procs += [p, *p.children(recursive=True)]
            except psutil.Error:
                pass
        return procs

    def _run(self) -> None:
        psutil.cpu_percent(None)
        while not self._stop.wait(0.1):
            rss = 0
            for p in self._procs():
                try:
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            self.rss_peak = max(self.rss_peak, rss // 2**20)
            self.vram_peak = max(self.vram_peak, vram_used_mb())
            self.avail_min = min(self.avail_min, psutil.virtual_memory().available // 2**20)
            self.cpu_samples.append(psutil.cpu_percent(None))

    def __enter__(self) -> "PeakTracker":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()

    def report(self) -> dict:
        cpu = self.cpu_samples or [0.0]
        return {
            "rss_peak_mb": self.rss_peak,
            "vram_delta_peak_mb": max(0, self.vram_peak - self.vram_base),
            "system_ram_available_min_mb": self.avail_min,
            "reserve_kept": self.avail_min >= BUDGET.ram_min_available_mb,
            "system_cpu_mean_pct": round(statistics.fmean(cpu), 1),
            "system_cpu_p95_pct": round(pct(cpu, 95), 1),
        }


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(xs: list[float]) -> dict:
    return {"n": len(xs), "p50": round(pct(xs, 50), 1), "p95": round(pct(xs, 95), 1), "mean": round(statistics.fmean(xs), 1) if xs else None}


def hardware_block() -> dict:
    gpu = HW.gpus[0].name if HW.gpus else "none"
    return {
        "date": date.today().isoformat(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor(),
        "cpu_logical": HW.cpu_logical,
        "ram_total_mb": HW.ram_total_mb,
        "gpu": gpu,
        "vram_total_mb": HW.vram_total_mb,
        "profile": pick_profile(HW),
        "budget": BUDGET.summary(),
        "pinned_cpus": PINNED,
    }


def save(section: str, data: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{date.today().isoformat()}_{pick_profile(HW)}.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"hardware": hardware_block()}
    doc[section] = data
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def now() -> float:
    return time.perf_counter()
