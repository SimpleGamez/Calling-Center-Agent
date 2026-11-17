"""Shared machinery for JSON-over-websocket telephony protocols (Twilio, Exotel, Plivo)."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import structlog

from ..audio import INTERNAL_RATE, Resampler, mulaw_decode, mulaw_encode
from .base import AudioIn, CallStopped, Transport, TransportEvent, WsChannel

log = structlog.get_logger(__name__)


class JsonWsTransport(Transport):
    """Base for providers that send base64 audio in JSON frames over a websocket.

    Subclasses implement `_parse(msg) -> list[TransportEvent]` and the outbound message
    builders. Audio encoding on the wire is `mulaw` or `l16` (PCM16LE) at `wire_rate`.
    """

    wire_encoding: str = "mulaw"

    def __init__(self, ws: WsChannel, wire_rate: int = 8000, wire_encoding: str | None = None) -> None:
        super().__init__()
        self.ws = ws
        self.wire_rate = wire_rate
        if wire_encoding:
            self.wire_encoding = wire_encoding
        self._up = Resampler(wire_rate, INTERNAL_RATE)
        self._down = Resampler(INTERNAL_RATE, wire_rate)

    # ---- codec helpers
    def _decode_payload(self, b64: str) -> bytes:
        raw = base64.b64decode(b64)
        pcm = mulaw_decode(raw) if self.wire_encoding == "mulaw" else raw
        return self._up.process_bytes(pcm)

    def _encode_payload(self, pcm16k: bytes) -> str:
        pcm = self._down.process_bytes(pcm16k)
        raw = mulaw_encode(pcm) if self.wire_encoding == "mulaw" else pcm
        return base64.b64encode(raw).decode("ascii")

    def _reconfigure(self, wire_rate: int, encoding: str) -> None:
        if wire_rate != self.wire_rate or encoding != self.wire_encoding:
            self.wire_rate = wire_rate
            self.wire_encoding = encoding
            self._up = Resampler(wire_rate, INTERNAL_RATE)
            self._down = Resampler(INTERNAL_RATE, wire_rate)

    # ---- subclass hooks
    def _parse(self, msg: dict[str, Any]) -> list[TransportEvent]:  # pragma: no cover
        raise NotImplementedError

    def _media_msg(self, payload_b64: str) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError

    def _clear_msg(self) -> dict[str, Any] | None:  # pragma: no cover
        raise NotImplementedError

    def _mark_msg(self, name: str) -> dict[str, Any] | None:  # pragma: no cover
        raise NotImplementedError

    # ---- Transport API
    async def events(self) -> AsyncIterator[TransportEvent]:
        while not self.closed:
            raw = await self.ws.recv()
            if raw is None:
                self.closed = True
                yield CallStopped(reason="socket_closed")
                return
            if isinstance(raw, bytes):
                try:
                    raw = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                log.warning("transport.bad_json", provider=self.provider)
                continue
            for ev in self._parse(msg):
                yield ev
                if isinstance(ev, CallStopped):
                    self.closed = True
                    return

    async def send_audio(self, pcm: bytes) -> None:
        if self.closed:
            return
        await self.ws.send_text(json.dumps(self._media_msg(self._encode_payload(pcm))))

    async def clear(self) -> None:
        if self.closed:
            return
        msg = self._clear_msg()
        if msg is not None:
            await self.ws.send_text(json.dumps(msg))

    async def send_mark(self, name: str) -> None:
        if self.closed:
            return
        msg = self._mark_msg(name)
        if msg is not None:
            await self.ws.send_text(json.dumps(msg))

    async def hangup(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.ws.close()


def media_audio(transport: JsonWsTransport, payload: str | None) -> list[TransportEvent]:
    if not payload:
        return []
    return [AudioIn(pcm=transport._decode_payload(payload))]
