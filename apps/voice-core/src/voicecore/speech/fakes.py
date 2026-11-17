"""Deterministic fake engines: run the full agent pipeline without models (tests, CI, demos)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from ..audio.tones import tone
from .interfaces import Transcript


class FakeASR:
    """Returns scripted transcripts, one per utterance, in order (cycling)."""

    name = "fake-asr"

    def __init__(self, script: list[str] | None = None, finalize_delay_s: float = 0.02) -> None:
        self.script = script or ["hello"]
        self.finalize_delay_s = finalize_delay_s
        self.utterances = 0
        self.bytes_seen = 0

    def create_stream(self, language: str = "auto") -> "_FakeStream":
        return _FakeStream(self)


class _FakeStream:
    def __init__(self, e: FakeASR) -> None:
        self.e = e
        self.n = 0

    async def accept(self, pcm: bytes) -> Transcript | None:
        self.e.bytes_seen += len(pcm)
        self.n += len(pcm)
        if self.n >= 16000 * 2 * 0.3 and self.n - len(pcm) < 16000 * 2 * 0.3:
            text = self.e.script[self.e.utterances % len(self.e.script)]
            return Transcript(" ".join(text.split()[:2]), False, "en")
        return None

    async def finish(self) -> Transcript:
        await asyncio.sleep(self.e.finalize_delay_s)
        text = self.e.script[self.e.utterances % len(self.e.script)]
        self.e.utterances += 1
        return Transcript(text, True, "hi" if any("ऀ" <= c <= "ॿ" for c in text) else "en")


class FakeLLM:
    """Streams a scripted reply word by word; `reply_fn(messages)` overrides the script."""

    name = "fake-llm"

    def __init__(self, replies: list[str] | None = None, ttft_s: float = 0.05, per_token_s: float = 0.01, reply_fn=None) -> None:  # noqa: ANN001
        self.replies = replies or ["Sure, I can help with that."]
        self.ttft_s, self.per_token_s, self.reply_fn = ttft_s, per_token_s, reply_fn
        self.calls: list[list[dict]] = []
        self.cancelled = 0

    async def stream_chat(self, messages: list[dict], max_tokens: int = 120, temperature: float = 0.3, json_schema=None) -> AsyncIterator[str]:  # noqa: ANN001
        self.calls.append(messages)
        text = self.reply_fn(messages) if self.reply_fn else self.replies[(len(self.calls) - 1) % len(self.replies)]
        try:
            await asyncio.sleep(self.ttft_s)
            for i, w in enumerate(text.split(" ")):
                yield (" " if i else "") + w
                await asyncio.sleep(self.per_token_s)
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled += 1
            raise

    async def aclose(self) -> None:
        pass


class FakeTTS:
    """A 300 Hz tone, 60 ms per word, after `delay_s`."""

    name = "fake-tts"

    def __init__(self, delay_s: float = 0.02) -> None:
        self.delay_s = delay_s
        self.texts: list[str] = []

    async def synthesize(self, text: str, language: str = "en") -> bytes:
        self.texts.append(text)
        await asyncio.sleep(self.delay_s)
        return tone(300, max(60, 60 * len(text.split())))
