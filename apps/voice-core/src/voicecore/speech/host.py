"""SpeechHost: owns the process-wide engines (shared by all calls) and loads them safely.

Loading order is LLM server -> ASR -> TTS. Before each, the resource monitor must confirm the
load keeps the headroom reserve (D-007). If not, the host waits (state `waiting_for_resources`)
and retries, so the machine is never squeezed. Calls are refused until the host is `ready`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog
import yaml

from ..config import REPO_ROOT, Settings, config_dir
from ..resources import ResourceMonitor, apply_torch_limits, onnx_session_options
from .fakes import FakeASR, FakeLLM, FakeTTS

log = structlog.get_logger(__name__)


@dataclass
class PhraseCache:
    """Pre-synthesized audio for frequent phrases (greeting, fillers, confirmations): ~0 ms TTS."""

    audio: dict[tuple[str, str], bytes] = field(default_factory=dict)

    def get(self, text: str, language: str = "en") -> bytes | None:
        return self.audio.get((language, text.strip()))

    async def warm(self, tts, phrases: list[tuple[str, str]]) -> None:  # noqa: ANN001
        for text, lang in phrases:
            key = (lang, text.strip())
            if key not in self.audio:
                self.audio[key] = await tts.synthesize(text, lang)


def load_models_config() -> dict[str, Any]:
    p = config_dir() / "models.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


class SpeechHost:
    def __init__(self, settings: Settings, monitor: ResourceMonitor, phrases: list[tuple[str, str]] | None = None) -> None:
        self.settings = settings
        self.monitor = monitor
        self.phrases = phrases or []
        self.state = "idle"
        self.detail = ""
        self.asr = None
        self.llm = None
        self.tts = None
        self.cache = PhraseCache()
        self.llm_server = None
        self._task: asyncio.Task | None = None
        self.models_dir = Path(settings.models_dir) if settings.models_dir else REPO_ROOT / "models"
        self._asr_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr")
        self._tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self.on_ready: list[Callable[[], None]] = []

    # ------------------------------------------------------------------ factories
    @classmethod
    def with_engines(cls, settings: Settings, monitor: ResourceMonitor, asr, llm, tts, phrases=None) -> "SpeechHost":  # noqa: ANN001
        h = cls(settings, monitor, phrases)
        h.asr, h.llm, h.tts = asr, llm, tts
        h._engines_injected = True
        return h

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def status(self) -> dict:
        return {
            "state": self.state,
            "detail": self.detail,
            "engines": {k: getattr(getattr(self, k), "name", None) for k in ("asr", "llm", "tts")},
            "cached_phrases": len(self.cache.audio),
        }

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._load_loop(), name="speech-host-load")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        if self.llm_server:
            await self.llm_server.stop()
        if self.llm is not None and hasattr(self.llm, "aclose"):
            await self.llm.aclose()
        self._asr_pool.shutdown(wait=False, cancel_futures=True)
        self._tts_pool.shutdown(wait=False, cancel_futures=True)

    async def _load_loop(self) -> None:
        while True:
            try:
                await self._load_all()
                await self.cache.warm(self.tts, self.phrases)
                self.state, self.detail = "ready", ""
                log.info("speech.ready", **self.status()["engines"], cached_phrases=len(self.cache.audio))
                for cb in self.on_ready:
                    cb()
                return
            except _WaitForResources as e:
                if self.state != "waiting_for_resources" or self.detail != str(e):
                    log.warning("speech.waiting_for_resources", reason=str(e))
                self.state, self.detail = "waiting_for_resources", str(e)
                await asyncio.sleep(self.settings.model_load_retry_s)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # missing files, crashed server: report, retry slowly
                log.exception("speech.load_failed")
                self.state, self.detail = "failed", f"{type(e).__name__}: {e}"
                await asyncio.sleep(max(30.0, self.settings.model_load_retry_s))

    def _profile_need(self, component: str) -> tuple[int, int]:
        m = (self.settings.profile_data.get("models") or {}).get(component) or {}
        return int(m.get("ram_mb", 0)), int(m.get("vram_mb", 0))

    def _guard(self, component: str) -> None:
        if not self.settings.resource_guard:
            return
        ram, vram = self._profile_need(component)
        ok, why = self.monitor.can_allocate(ram_mb=ram, vram_mb=vram)
        if not ok:
            raise _WaitForResources(f"{component}: {why}")

    async def _load_all(self) -> None:
        if getattr(self, "_engines_injected", False):
            return
        if self.settings.engines == "fake":
            self.asr = self.asr or FakeASR()
            self.llm = self.llm or FakeLLM()
            self.tts = self.tts or FakeTTS()
            return
        cfg = load_models_config()
        self.state = "loading"
        if self.llm is None:
            await self._load_llm(cfg.get("llm", {}))
        if self.asr is None:
            self._guard("asr")
            self.detail = "loading ASR"
            self.asr = await asyncio.to_thread(self._make_asr, cfg.get("asr", {}))
        if self.tts is None:
            self._guard("tts")
            self.detail = "loading TTS"
            self.tts = await asyncio.to_thread(self._make_tts, cfg.get("tts", {}))

    async def _load_llm(self, cfg: dict) -> None:
        from .llm_llamacpp import LlamaCppClient, LlamaServerProcess, find_llama_server  # noqa: PLC0415

        if self.settings.llm_url:  # externally managed server
            client = LlamaCppClient(self.settings.llm_url)
            if not await client.health():
                await client.aclose()
                raise RuntimeError(f"LLM server at {self.settings.llm_url} is not healthy")
            self.llm = client
            return
        self._guard("llm")
        self.detail = "starting LLM server"
        opt = cfg["options"][self.settings.llm_model or cfg["default"]]
        slots = max(1, self.settings.max_concurrent_calls)
        logs = REPO_ROOT / "data" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        srv = LlamaServerProcess(
            find_llama_server(self.models_dir), self.models_dir / opt["file"], port=self.settings.llm_port,
            ctx=int(opt.get("ctx", 2048)) * slots, threads=self.monitor.budget.native_threads, log_path=logs / "llama-server.log",
            slots=slots,
        )
        await srv.start()
        self.llm_server = srv
        self.llm = LlamaCppClient(srv.url)

    def _make_asr(self, cfg: dict):  # noqa: ANN202
        from .asr_sherpa import SherpaStreamingASR  # noqa: PLC0415

        apply_torch_limits(self.monitor.budget)
        opt = cfg["options"][cfg["default"]]
        return SherpaStreamingASR(self.models_dir / opt["dir"], threads=int(opt.get("threads", 2)), executor=self._asr_pool)

    def _make_tts(self, cfg: dict):  # noqa: ANN202
        from .tts_kokoro import KokoroTTS  # noqa: PLC0415

        opt = cfg["options"][cfg["default"]]
        return KokoroTTS(self.models_dir / opt["dir"], voice_en=opt.get("voice_en", "af_heart"), voice_hi=opt.get("voice_hi", "hf_alpha"),
                         session_options=onnx_session_options(self.monitor.budget), executor=self._tts_pool)


class _WaitForResources(Exception):
    pass
