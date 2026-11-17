"""Per-call session: binds a Transport to a CallHandler through the PlaybackBuffer."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import hmac
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import structlog

from ..transport import (
    AudioIn,
    CallInfo,
    CallStarted,
    CallStopped,
    DtmfIn,
    MarkPlayed,
    Transport,
)
from .playback import PlaybackBuffer

log = structlog.get_logger(__name__)


@dataclass
class CallContext:
    info: CallInfo
    transport: Transport
    playback: PlaybackBuffer
    started_at: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)  # handler scratch space
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    end_reason: str = ""
    log: Any = None

    async def hangup(self, reason: str = "agent_hangup", drain: bool = True) -> None:
        """End the call, optionally letting queued audio finish first."""
        if self.ended.is_set():
            return
        if drain:
            await self.playback.wait_idle(timeout=15)
        self.end_reason = self.end_reason or reason
        self.ended.set()
        await self.transport.hangup()


class CallHandler(Protocol):
    async def on_start(self, ctx: CallContext) -> None: ...
    async def on_audio(self, ctx: CallContext, ev: AudioIn) -> None: ...
    async def on_dtmf(self, ctx: CallContext, digit: str) -> None: ...
    async def on_mark(self, ctx: CallContext, name: str) -> None: ...
    async def on_stop(self, ctx: CallContext, reason: str) -> None: ...


HandlerFactory = Callable[[CallInfo], CallHandler]


class CallRegistry:
    """In-process registry of live calls (dashboard and health use it; Redis mirrors it later)."""

    def __init__(self, keep_history: int = 100) -> None:
        self._calls: dict[str, CallContext] = {}
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=keep_history)
        self.recent_turns: collections.deque = collections.deque(maxlen=500)  # TurnMetrics, for latency stats

    def add(self, ctx: CallContext) -> None:
        self._calls[ctx.info.call_id] = ctx

    def remove(self, call_id: str) -> None:
        ctx = self._calls.pop(call_id, None)
        if ctx is not None:
            self.history.append({
                "call_id": call_id, "provider": ctx.info.provider, "direction": ctx.info.direction,
                "tenant": ctx.info.params.get("tenant", ""), "started_at": ctx.started_at,
                "duration_s": round(time.time() - ctx.started_at, 1), "end_reason": ctx.end_reason,
                "turns": ctx.data.get("turns", []),
            })

    def get(self, call_id: str) -> dict[str, Any] | None:
        ctx = self._calls.get(call_id)
        if ctx is not None:
            handler_turns = [t.public() for t in getattr(ctx.data.get("handler"), "turns", [])]
            return {"call_id": call_id, "live": True, "turns": handler_turns}
        for h in reversed(self.history):
            if h["call_id"] == call_id:
                return {**h, "live": False}
        return None

    def __len__(self) -> int:
        return len(self._calls)

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "call_id": c.info.call_id,
                "provider": c.info.provider,
                "direction": c.info.direction,
                "from": c.info.from_number,
                "to": c.info.to_number,
                "tenant": c.info.params.get("tenant", ""),
                "duration_s": round(time.time() - c.started_at, 1),
            }
            for c in self._calls.values()
        ]


def stream_token(secret: str, call_id: str) -> str:
    return hmac.new(secret.encode(), call_id.encode(), hashlib.sha256).hexdigest()[:32]


@dataclass
class SessionLimits:
    max_duration_s: float = 1800.0
    inbound_idle_timeout_s: float = 30.0  # no events from provider -> assume dead leg
    lead_ms: int = 100
    stream_secret: str = ""  # if set, CallInfo.params["token"] must match stream_token()


async def run_call(
    transport: Transport,
    handler_factory: HandlerFactory,
    registry: CallRegistry | None = None,
    limits: SessionLimits | None = None,
) -> CallContext | None:
    """Drive one call to completion. Returns the context (None if the call never started)."""
    limits = limits or SessionLimits()
    events = transport.events().__aiter__()
    ctx: CallContext | None = None
    handler: CallHandler | None = None
    deadline_task: asyncio.Task | None = None
    reason = "remote_hangup"

    async def _next() -> Any:
        return await asyncio.wait_for(events.__anext__(), timeout=limits.inbound_idle_timeout_s)

    try:
        while True:
            try:
                ev = await _next()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                reason = "inbound_idle_timeout"
                break

            if isinstance(ev, CallStarted):
                if ctx is not None:
                    continue
                info = ev.info
                if limits.stream_secret and not hmac.compare_digest(
                    info.params.get("token", ""), stream_token(limits.stream_secret, info.call_id)
                ):
                    log.warning("call.rejected_bad_token", call_id=info.call_id)
                    reason = "auth_failed"
                    await transport.hangup()
                    break
                info.params.pop("token", None)
                playback = PlaybackBuffer(
                    transport.send_audio, transport.clear, transport.send_mark, lead_ms=limits.lead_ms
                )
                ctx = CallContext(info=info, transport=transport, playback=playback)
                ctx.log = log.bind(call_id=info.call_id, provider=info.provider)
                playback.on_mark_played = lambda n, c=ctx: _spawn(handler.on_mark(c, n))  # type: ignore[union-attr]
                handler = handler_factory(info)
                ctx.data["handler"] = handler
                if registry is not None:
                    registry.add(ctx)
                playback.start()
                ctx.log.info("call.started", direction=info.direction, to=info.to_number)
                deadline_task = asyncio.create_task(_deadline(ctx, limits.max_duration_s))
                await handler.on_start(ctx)
            elif ctx is None or handler is None:
                continue  # media before start: ignore
            elif isinstance(ev, AudioIn):
                await handler.on_audio(ctx, ev)
            elif isinstance(ev, DtmfIn):
                ctx.log.info("call.dtmf", digit=ev.digit)
                await handler.on_dtmf(ctx, ev.digit)
            elif isinstance(ev, MarkPlayed):
                pass  # provider-side mark acks; local marks fire from PlaybackBuffer
            elif isinstance(ev, CallStopped):
                reason = ev.reason
                break
            if ctx is not None and ctx.ended.is_set():
                reason = ctx.end_reason
                break
    finally:
        if deadline_task:
            deadline_task.cancel()
        if ctx is not None:
            ctx.end_reason = ctx.end_reason or reason
            ctx.ended.set()
            await ctx.playback.stop()
            if handler is not None:
                try:
                    await handler.on_stop(ctx, ctx.end_reason)
                except Exception:
                    ctx.log.exception("call.on_stop_failed")
            if registry is not None:
                registry.remove(ctx.info.call_id)
            ctx.log.info("call.ended", reason=ctx.end_reason, duration_s=round(time.time() - ctx.started_at, 2))
        if not transport.closed:
            try:
                await transport.hangup()
            except Exception:
                pass
    return ctx


_bg: set[asyncio.Task] = set()


def _spawn(coro) -> None:  # noqa: ANN001
    t = asyncio.ensure_future(coro)
    _bg.add(t)
    t.add_done_callback(_bg.discard)


async def _deadline(ctx: CallContext, seconds: float) -> None:
    await asyncio.sleep(seconds)
    ctx.log.warning("call.max_duration_reached", seconds=seconds)
    ctx.end_reason = "max_duration"
    await ctx.hangup("max_duration", drain=False)
