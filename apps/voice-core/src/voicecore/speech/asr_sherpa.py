"""Streaming ASR via sherpa-onnx (default model: NVIDIA Nemotron-3.5-ASR-Streaming-0.6B int8, D-009)."""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .interfaces import Transcript

# Nemotron "auto" mode may append a language tag after the final punctuation.
_TAG = re.compile(r"\s*(?:<\|?|\[)([a-z]{2,3}(?:[-_][A-Za-z]{2})?)(?:\|?>|\])\s*$")
TAIL_SILENCE_S = 0.3  # flush the last 160 ms chunk (D-009)


def detect_language(text: str) -> str:
    if any("ऀ" <= ch <= "ॿ" for ch in text):
        return "hi"
    return "en" if text.strip() else ""


def clean(text: str) -> tuple[str, str]:
    """Strip a trailing language tag; return (text, language)."""
    lang = ""
    m = _TAG.search(text)
    if m:
        lang = m.group(1).split("-")[0].split("_")[0].lower()
        text = text[: m.start()]
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text, lang or detect_language(text)


class SherpaStreamingASR:
    def __init__(self, model_dir: Path, threads: int = 2, executor: ThreadPoolExecutor | None = None) -> None:
        import sherpa_onnx  # noqa: PLC0415 - optional heavy dependency

        d = Path(model_dir)
        if not (d / "tokens.txt").exists():
            raise FileNotFoundError(f"ASR model not found in {d} (run: python bench/fetch.py asr.nemotron35-160ms)")
        self.name = f"sherpa:{d.name}"
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"),
            num_threads=threads,
            sample_rate=16000,
        )
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="asr")

    def create_stream(self, language: str = "auto") -> "_SherpaStream":
        return _SherpaStream(self, language)


class _SherpaStream:
    def __init__(self, engine: SherpaStreamingASR, language: str) -> None:
        self.e = engine
        self.s = engine.rec.create_stream()
        if language and language != "auto" and self.s.has_option("language"):
            self.s.set_option("language", language)
        self._last = ""

    def _feed(self, x: np.ndarray, finish: bool = False) -> str:
        rec, s = self.e.rec, self.s
        if x.size:
            s.accept_waveform(16000, x)
        if finish:
            s.accept_waveform(16000, np.zeros(int(16000 * TAIL_SILENCE_S), np.float32))
            s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        return rec.get_result(s)

    async def accept(self, pcm: bytes) -> Transcript | None:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        loop = asyncio.get_running_loop()
        raw = await loop.run_in_executor(self.e.executor, self._feed, x)
        if raw != self._last:
            self._last = raw
            text, lang = clean(raw)
            return Transcript(text, False, lang)
        return None

    async def finish(self) -> Transcript:
        loop = asyncio.get_running_loop()
        raw = await loop.run_in_executor(self.e.executor, self._feed, np.zeros(0, np.float32), True)
        text, lang = clean(raw)
        return Transcript(text, True, lang)
