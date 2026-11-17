"""Milestone (a) echo bot: proves bidirectional streaming, pacing, flush, DTMF and hang-up.

Behaviour:
  * plays a short ready beep on connect
  * echoes caller audio back after `delay_ms` (so the caller hears themselves)
  * DTMF '#' -> flush (barge-in primitive), '*' -> hang up, other digits -> DTMF tone feedback
"""

from __future__ import annotations

from ..audio import FRAME_MS
from ..audio.tones import DTMF_FREQS, dtmf_tone, silence, tone
from ..gateway import CallContext
from ..transport import AudioIn


class EchoHandler:
    def __init__(self, delay_ms: int = 0) -> None:
        self.delay_frames = max(0, delay_ms // FRAME_MS)
        self._delay: list[bytes] = []
        self.flushes: list = []
        self.marks: list[str] = []

    async def on_start(self, ctx: CallContext) -> None:
        ctx.playback.enqueue(tone(880, 150))
        ctx.playback.enqueue(silence(60))
        ctx.playback.mark("ready")

    async def on_audio(self, ctx: CallContext, ev: AudioIn) -> None:
        if self.delay_frames:
            self._delay.append(ev.pcm)
            if len(self._delay) <= self.delay_frames:
                return
            ctx.playback.enqueue(self._delay.pop(0))
        else:
            ctx.playback.enqueue(ev.pcm)

    async def on_dtmf(self, ctx: CallContext, digit: str) -> None:
        if digit == "#":
            self._delay.clear()
            res = await ctx.playback.flush()
            self.flushes.append(res)
            ctx.log.info("echo.flush", dropped_ms=res.dropped_ms, inflight_ms=res.inflight_ms)
        elif digit == "*":
            await ctx.hangup("caller_requested", drain=False)
        elif digit in DTMF_FREQS:
            ctx.playback.enqueue(dtmf_tone(digit))

    async def on_mark(self, ctx: CallContext, name: str) -> None:
        self.marks.append(name)

    async def on_stop(self, ctx: CallContext, reason: str) -> None:
        pass
