"""Resource budget: keep a fixed share of CPU, RAM and VRAM free for the rest of the machine.

Defaults reserve 20% of each (the user requirement is 15-20% headroom; we take the safe end).

Enforcement layers:
  1. CPU  - hard: process CPU affinity limited to floor(logical * (1 - reserve)) CPUs, and
            every native thread pool (OpenMP/MKL/OpenBLAS/torch/ONNX) capped to that count.
  2. CPU  - soft: admission control refuses new calls while smoothed *system* CPU > limit.
  3. RAM  - soft: admission control + pre-allocation checks keep *system* available memory
            >= reserve, whatever other apps are using. (Docker: hard mem_limit too.)
  4. VRAM - hard: torch per-process memory fraction; model plan is checked against the budget
            before anything loads; admission refuses calls when GPU memory is above budget.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import psutil

from .hardware import HardwareInfo

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "CT2_INTER_THREADS",  # faster-whisper / CTranslate2
)


@dataclass(slots=True)
class ResourceBudget:
    reserve_cpu: float
    reserve_ram: float
    reserve_vram: float
    cpu_logical: int
    cpus_allowed: int
    ram_total_mb: int
    vram_total_mb: int

    @classmethod
    def from_hardware(
        cls, hw: HardwareInfo, reserve_cpu: float = 0.20, reserve_ram: float = 0.20, reserve_vram: float = 0.20
    ) -> "ResourceBudget":
        for r in (reserve_cpu, reserve_ram, reserve_vram):
            if not 0.0 <= r < 1.0:
                raise ValueError("reserve fractions must be in [0, 1)")
        cpus = max(1, math.floor(hw.cpu_logical * (1 - reserve_cpu)))
        return cls(reserve_cpu, reserve_ram, reserve_vram, hw.cpu_logical, cpus, hw.ram_total_mb, hw.vram_total_mb)

    # ---- derived limits
    @property
    def cpu_limit_pct(self) -> float:
        """System-wide CPU% above which we stop taking new work."""
        return (1 - self.reserve_cpu) * 100

    @property
    def ram_min_available_mb(self) -> int:
        """System available memory must stay at or above this."""
        return int(self.ram_total_mb * self.reserve_ram)

    @property
    def vram_budget_mb(self) -> int:
        return int(self.vram_total_mb * (1 - self.reserve_vram))

    @property
    def native_threads(self) -> int:
        """Threads per native pool. Several pools (ASR, TTS, LLM) run concurrently, so each
        gets a share rather than all allowed CPUs; never below 1."""
        return max(1, self.cpus_allowed // 2)

    def summary(self) -> dict:
        return {
            "reserve": {"cpu": self.reserve_cpu, "ram": self.reserve_ram, "vram": self.reserve_vram},
            "cpus_allowed": f"{self.cpus_allowed}/{self.cpu_logical}",
            "native_threads_per_pool": self.native_threads,
            "cpu_limit_pct": round(self.cpu_limit_pct, 1),
            "ram_min_available_mb": self.ram_min_available_mb,
            "vram_budget_mb": self.vram_budget_mb,
        }


def apply_thread_env(budget: ResourceBudget) -> None:
    """Cap native thread pools. Must run before numpy/torch/onnxruntime are imported.
    Explicit user env values are respected if they are already lower."""
    n = budget.native_threads
    for var in THREAD_ENV_VARS:
        cur = os.environ.get(var)
        if cur is None or not cur.isdigit() or int(cur) > n:
            os.environ[var] = str(n)


def apply_cpu_affinity(budget: ResourceBudget) -> list[int] | None:
    """Pin this process (and threads it creates) to the first `cpus_allowed` logical CPUs.

    On hybrid Intel CPUs, low indices are performance-core threads, so the reserved CPUs
    are mostly efficiency cores, which the OS and foreground apps can still use."""
    try:
        proc = psutil.Process()
        if not hasattr(proc, "cpu_affinity"):
            return None  # macOS
        current = proc.cpu_affinity()
        allowed = current[: budget.cpus_allowed]
        if allowed and len(allowed) < len(current):
            proc.cpu_affinity(allowed)
        return allowed
    except (psutil.Error, OSError, ValueError):
        return None


def apply_torch_limits(budget: ResourceBudget, device: int = 0) -> bool:
    """Call from model loaders after importing torch. Caps CUDA caching allocator + threads."""
    try:
        import torch  # noqa: PLC0415 - optional, heavy
    except ImportError:
        return False
    torch.set_num_threads(budget.native_threads)
    try:
        torch.set_num_interop_threads(max(1, budget.native_threads // 2))
    except RuntimeError:
        pass  # can only be set once, before parallel work starts
    if torch.cuda.is_available() and budget.vram_total_mb:
        torch.cuda.set_per_process_memory_fraction(1 - budget.reserve_vram, device)
    return True


def onnx_session_options(budget: ResourceBudget):  # noqa: ANN201
    """onnxruntime SessionOptions with capped thread pools (Silero VAD, Kokoro, rerankers)."""
    import onnxruntime as ort  # noqa: PLC0415

    so = ort.SessionOptions()
    so.intra_op_num_threads = budget.native_threads
    so.inter_op_num_threads = 1
    return so


class ModelPlanError(RuntimeError):
    pass


def check_model_plan(budget: ResourceBudget, vram_mb: dict[str, int], ram_mb: dict[str, int], available_ram_mb: int) -> dict:
    """Refuse to start if the configured models cannot fit inside the budget.

    `vram_mb` / `ram_mb` are per-model resident estimates from the profile (measured in bench/)."""
    vram_total = sum(vram_mb.values())
    ram_total = sum(ram_mb.values())
    problems = []
    if budget.vram_total_mb == 0 and vram_total > 0:
        problems.append(f"profile places {vram_total} MB on GPU but no GPU was detected")
    elif vram_total > budget.vram_budget_mb:
        problems.append(f"GPU plan {vram_total} MB > budget {budget.vram_budget_mb} MB ({vram_mb})")
    ram_headroom = available_ram_mb - budget.ram_min_available_mb
    if ram_total > ram_headroom:
        problems.append(
            f"RAM plan {ram_total} MB > headroom {ram_headroom} MB "
            f"(available {available_ram_mb} MB, keeping {budget.ram_min_available_mb} MB free)"
        )
    report = {"vram_plan_mb": vram_total, "ram_plan_mb": ram_total, "problems": problems}
    if problems:
        raise ModelPlanError("; ".join(problems))
    return report


def plan_from_profile(profile: dict) -> tuple[dict[str, int], dict[str, int]]:
    """(vram_mb, ram_mb) per component from a profile document, incl. CUDA context overhead."""
    vram: dict[str, int] = {}
    ram: dict[str, int] = {}
    for name, m in (profile.get("models") or {}).items():
        if m.get("vram_mb"):
            vram[name] = int(m["vram_mb"])
        if m.get("ram_mb"):
            ram[name] = int(m["ram_mb"])
    gpu = profile.get("gpu") or {}
    ctx = int(gpu.get("processes", 0)) * int(gpu.get("cuda_context_mb", 0))
    if ctx:
        vram["cuda_contexts"] = ctx
    return vram, ram
