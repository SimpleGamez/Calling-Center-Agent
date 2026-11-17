"""Hardware-aware resource budgeting (keeps a configurable share of the machine free)."""

from .budget import (
    ModelPlanError,
    ResourceBudget,
    apply_cpu_affinity,
    apply_thread_env,
    apply_torch_limits,
    check_model_plan,
    onnx_session_options,
    plan_from_profile,
)
from .hardware import GpuInfo, HardwareInfo, detect, pick_profile
from .monitor import ResourceMonitor, Sample

__all__ = [
    "GpuInfo",
    "HardwareInfo",
    "ModelPlanError",
    "ResourceBudget",
    "ResourceMonitor",
    "Sample",
    "apply_cpu_affinity",
    "apply_thread_env",
    "apply_torch_limits",
    "check_model_plan",
    "detect",
    "onnx_session_options",
    "pick_profile",
    "plan_from_profile",
]
