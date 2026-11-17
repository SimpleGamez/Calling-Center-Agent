"""Provider-agnostic telephony transport interface.

A transport turns a provider's wire protocol into a stream of typed events carrying
internal-format audio (PCM16LE mono 16 kHz), and turns our outbound audio and control
calls back into the provider protocol. Everything provider-specific stays inside the adapter.
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, Union


# --------------------------------------------------------------------------- events


@dataclass(slots=True)
class CallInfo:
    call_id: str
    provider: str
    stream_id: str = ""
    from_number: str = ""
    to_number: str = ""
    direction: str = "inbound"  # inbound | outbound
    params: dict[str, str] = field(default_factory=dict)  # custom params (tenant, campaign, ...)


@dataclass(slots=True)
class CallStarted:
    info: CallInfo


@dataclass(slots=True)
class AudioIn:
    pcm: bytes  # PCM16LE mono @ INTERNAL_RATE
    ts_ms: float | None = None  # provider media timestamp if available


@dataclass(slots=True)
class DtmfIn:
    digit: str


@dataclass(slots=True)
class MarkPlayed:
    name: str


@dataclass(slots=True)
class CallStopped:
    reason: str = "remote_hangup"


TransportEvent = Union[CallStarted, AudioIn, DtmfIn, MarkPlayed, CallStopped]


# --------------------------------------------------------------------------- websocket abstraction


class WsChannel(Protocol):
    """Minimal websocket surface so adapters are testable without a server."""

    async def recv(self) -> str | bytes | None: ...  # None == closed
    async def send_text(self, data: str) -> None: ...
    async def send_bytes(self, data: bytes) -> None: ...
    async def close(self, code: int = 1000) -> None: ...


class StarletteWs:
    """Adapts a starlette/FastAPI WebSocket to WsChannel."""

    def __init__(self, ws) -> None:  # noqa: ANN001 - starlette type optional at import
        self._ws = ws
        self._closed = False

    async def recv(self) -> str | bytes | None:
        if self._closed:
            return None
        msg = await self._ws.receive()
        if msg["type"] == "websocket.disconnect":
            self._closed = True
            return None
        if msg.get("text") is not None:
            return msg["text"]
        if msg.get("bytes") is not None:
            return msg["bytes"]
        return ""

    async def send_text(self, data: str) -> None:
        if not self._closed:
            await self._ws.send_text(data)

    async def send_bytes(self, data: bytes) -> None:
        if not self._closed:
            await self._ws.send_bytes(data)

    async def close(self, code: int = 1000) -> None:
        if not self._closed:
            self._closed = True
            try:
                await self._ws.close(code)
            except RuntimeError:
                pass  # already closed by peer


# --------------------------------------------------------------------------- transport


class Transport(abc.ABC):
    provider: str = "abstract"
    #: wire sample rate of the provider leg (informational; adapters convert internally)
    wire_rate: int = 16_000

    def __init__(self) -> None:
        self.info: CallInfo | None = None
        self.closed = False

    @abc.abstractmethod
    def events(self) -> AsyncIterator[TransportEvent]:
        """Async iterator of inbound events. Ends after CallStopped or socket close."""

    @abc.abstractmethod
    async def send_audio(self, pcm: bytes) -> None:
        """Send PCM16LE mono @ INTERNAL_RATE to the caller (already paced by the gateway)."""

    @abc.abstractmethod
    async def clear(self) -> None:
        """Ask the provider to drop any audio it has buffered but not yet played."""

    @abc.abstractmethod
    async def send_mark(self, name: str) -> None:
        """Request a MarkPlayed(name) event once audio sent so far has been played."""

    @abc.abstractmethod
    async def hangup(self) -> None:
        """End the call / media stream."""
