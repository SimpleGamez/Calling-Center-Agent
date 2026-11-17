"""Swappable engine interfaces for the speech pipeline.

Every engine has a real adapter (sherpa-onnx / llama.cpp / Kokoro) and a deterministic fake
(`fakes.py`) behind the same interface, so the full pipeline runs in tests without models.
All audio is PCM16LE mono 16 kHz (D-003).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class Transcript:
    text: str
    is_final: bool
    language: str = ""  # "en" | "hi" | "" (unknown)


class ASRStream(Protocol):
    async def accept(self, pcm: bytes) -> Transcript | None:
        """Feed audio; returns a partial transcript when the text changed."""

    async def finish(self) -> Transcript:
        """Caller stopped speaking: flush and return the final transcript."""


class ASREngine(Protocol):
    name: str

    def create_stream(self, language: str = "auto") -> ASRStream: ...


class LLMClient(Protocol):
    name: str

    def stream_chat(self, messages: list[dict], max_tokens: int = 120, temperature: float = 0.3) -> AsyncIterator[str]:
        """Yield text deltas. Closing the iterator (aclose) must cancel generation."""


@dataclass(slots=True)
class SpeechChunk:
    pcm: bytes  # PCM16LE mono 16 kHz
    text: str
    cached: bool = False


class TTSEngine(Protocol):
    name: str

    async def synthesize(self, text: str, language: str = "en") -> bytes:
        """Return PCM16LE mono 16 kHz for `text` (one clause)."""
