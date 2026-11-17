"""`python -m voicecore.server` / `voicecore` console script.

Resource limits are applied BEFORE numpy/torch/onnxruntime load, so their native thread
pools start capped. The app is therefore imported inside main().
"""

from __future__ import annotations


def main() -> None:
    from ..config import load_settings
    from ..logsetup import configure_logging
    from ..resources import ResourceBudget, apply_cpu_affinity, apply_thread_env, detect

    settings = load_settings()
    configure_logging(settings.log_level, settings.log_json)
    budget = ResourceBudget.from_hardware(detect(), settings.reserve_cpu, settings.reserve_ram, settings.reserve_vram)
    apply_thread_env(budget)
    pinned = apply_cpu_affinity(budget) if settings.cpu_affinity else None

    import structlog
    import uvicorn

    from .app import create_app

    structlog.get_logger("voicecore").info(
        "startup", profile=settings.profile, pinned_cpus=pinned, threads_per_pool=budget.native_threads
    )
    app = create_app(settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        ws_ping_interval=20,
        workers=1,  # one process; concurrency is asyncio. More workers would multiply model memory.
    )


if __name__ == "__main__":
    main()
