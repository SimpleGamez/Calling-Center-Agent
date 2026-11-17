"""Paced, flushable outbound playback buffer (see DECISIONS D-004).

Audio is released to the transport in real time with a small lead, so:
  * barge-in can drop everything not yet sent locally, and the provider holds at most
    `lead_ms` + network jitter (cleared with a provider `clear`);
  * we know when each frame is played at the caller (the AEC reference, and the exact
    point at which an utterance was cut);
  * marks fire locally at their play time and report as interrupted when flushed first.
"""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import structlog

from ..audio import FRAME_MS, INTERNAL_RATE, FrameChunker

log = structlog.get_logger(__name__)

SendFn = Callable[[bytes], Awaitable[None]]
ClearFn = Callable[[], Awaitable[None]]
MarkFn = Callable[[str], Awaitable[None]]


@dataclass(slots=True)
class FlushResult:
    dropped_ms: float  # queued locally, never sent
    inflight_ms: float  # sent to provider but not yet played (provider clear drops it)
    interrupted_marks: list[str] = field(default_factory=list)
    flush_latency_ms: float = 0.0  # time spent inside flush() incl. provider clear


@dataclass(slots=True)
class _Mark:
    name: str


class PlaybackBuffer:
    def __init__(
        self,
        send: SendFn,
        clear: ClearFn | None = None,
        send_mark: MarkFn | None = None,
        *,
        sample_rate: int = INTERNAL_RATE,
        frame_ms: int = FRAME_MS,
        lead_ms: int = 100,
        on_frame_sent: Callable[[bytes, float], None] | None = None,
        on_mark_played: Callable[[str], None] | None = None,
    ) -> None:
        self._send = send
        self._clear = clear
        self._send_mark = send_mark
        self.sample_rate = sample_rate
        self.frame_s = frame_ms / 1000
        self.lead_s = lead_ms / 1000
        self._chunker = FrameChunker(sample_rate, frame_ms)
        self._items: collections.deque[bytes | _Mark] = collections.deque()
        self._wake = asyncio.Event()
        self._gen = 0
        self._play_clock = 0.0  # loop time at which the next sent frame starts playing
        self._task: asyncio.Task | None = None
        self._mark_handles: dict[str, asyncio.TimerHandle] = {}
        self.on_frame_sent = on_frame_sent
        self.on_mark_played = on_mark_played
        self.frames_sent = 0
        self.underruns = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._task is None:
            self._play_clock = self._now()
            self._task = asyncio.create_task(self._writer(), name="playback-writer")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        for h in self._mark_handles.values():
            h.cancel()
        self._mark_handles.clear()

    # ------------------------------------------------------------------ producer API
    def enqueue(self, pcm: bytes) -> None:
        """Append PCM16 audio (any length). Partial frames wait for more data or end_segment()."""
        for f in self._chunker.push(pcm):
            self._items.append(f)
        self._wake.set()

    def end_segment(self) -> None:
        """No more audio for now: pad and release the residual partial frame."""
        tail = self._chunker.flush(pad=True)
        if tail:
            self._items.append(tail)
        self._wake.set()

    def mark(self, name: str) -> None:
        """Queue a mark; it fires (locally and at the provider) when audio before it has played."""
        self.end_segment()
        self._items.append(_Mark(name))
        self._wake.set()

    async def flush(self) -> FlushResult:
        """Barge-in: drop everything unplayed, locally and at the provider."""
        t0 = self._now()
        dropped = sum(1 for i in self._items if isinstance(i, bytes)) * self.frame_s
        dropped += self._chunker.pending / 2 / self.sample_rate
        inflight = max(0.0, self._play_clock - t0)
        interrupted = [i.name for i in self._items if isinstance(i, _Mark)]
        for name, h in list(self._mark_handles.items()):
            h.cancel()
            interrupted.append(name)
        self._mark_handles.clear()
        self._items.clear()
        self._chunker.reset()
        self._gen += 1
        self._play_clock = t0
        self._wake.set()
        if self._clear is not None and (inflight > 0 or dropped > 0):
            await self._clear()
        return FlushResult(
            dropped_ms=dropped * 1000,
            inflight_ms=inflight * 1000,
            interrupted_marks=interrupted,
            flush_latency_ms=(self._now() - t0) * 1000,
        )

    # ------------------------------------------------------------------ state
    @property
    def queued_ms(self) -> float:
        n = sum(1 for i in self._items if isinstance(i, bytes))
        return n * self.frame_s * 1000 + self._chunker.pending / 2 / self.sample_rate * 1000

    @property
    def inflight_ms(self) -> float:
        return max(0.0, self._play_clock - self._now()) * 1000

    @property
    def is_playing(self) -> bool:
        """True while the caller is (or is about to be) hearing agent audio."""
        return bool(self._items) or self._chunker.pending > 0 or self.inflight_ms > 0

    async def wait_idle(self, timeout: float | None = None) -> bool:
        async def _w() -> None:
            while self.is_playing:
                await asyncio.sleep(self.frame_s)

        try:
            await asyncio.wait_for(_w(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _now() -> float:
        return asyncio.get_running_loop().time()

    def _schedule_mark(self, name: str, at: float) -> None:
        loop = asyncio.get_running_loop()

        def _fire() -> None:
            self._mark_handles.pop(name, None)
            if self.on_mark_played:
                self.on_mark_played(name)

        self._mark_handles[name] = loop.call_at(at, _fire)

    async def _writer(self) -> None:
        while True:
            if not self._items:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=self.frame_s * 2)
                except asyncio.TimeoutError:
                    # Producer stalled mid-frame: release the residual so audio isn't stuck.
                    if self._chunker.pending:
                        self.underruns += 1
                        self.end_segment()
                continue
            now = self._now()
            if self._play_clock < now:
                self._play_clock = now  # (re)start after idle or underrun
            item = self._items[0]
            if isinstance(item, _Mark):
                self._items.popleft()
                self._schedule_mark(item.name, self._play_clock)
                if self._send_mark is not None:
                    await self._send_mark(item.name)
                continue
            wait = (self._play_clock - self.lead_s) - now
            if wait > 0:
                gen = self._gen
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=wait)
                except asyncio.TimeoutError:
                    pass
                if gen != self._gen:
                    continue  # flushed while waiting
                if self._now() < self._play_clock - self.lead_s:
                    continue  # woken early by an enqueue; re-evaluate
            if not self._items or self._items[0] is not item:
                continue
            self._items.popleft()
            play_at = self._play_clock
            self._play_clock += self.frame_s
            self.frames_sent += 1
            if self.on_frame_sent:
                self.on_frame_sent(item, play_at)
            try:
                await self._send(item)
            except Exception:  # transport gone; drop silently, session handles teardown
                log.debug("playback.send_failed", exc_info=True)
