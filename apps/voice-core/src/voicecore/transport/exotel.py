"""Exotel Voicebot (bidirectional stream) adapter.

STATUS: implemented from Exotel's published Voicebot applet protocol; NOT verified against a
live Exotel account. Audio is base64 raw PCM16LE ("slin") 8 kHz by default. Keys are snake_case.
Verify field names against your account's docs before production use (see docs/RUNBOOK.md).
"""

from __future__ import annotations

from typing import Any

from .base import CallInfo, CallStarted, CallStopped, DtmfIn, MarkPlayed, TransportEvent, WsChannel
from ._jsonws import JsonWsTransport, media_audio


class ExotelTransport(JsonWsTransport):
    provider = "exotel"

    def __init__(self, ws: WsChannel, wire_rate: int = 8000) -> None:
        super().__init__(ws, wire_rate=wire_rate, wire_encoding="l16")
        self.stream_sid = ""

    def _parse(self, msg: dict[str, Any]) -> list[TransportEvent]:
        ev = msg.get("event")
        if ev == "media":
            return media_audio(self, (msg.get("media") or {}).get("payload"))
        if ev == "start":
            start = msg.get("start") or {}
            self.stream_sid = msg.get("stream_sid") or start.get("stream_sid", "")
            fmt = start.get("media_format") or {}
            rate = int(fmt.get("sample_rate", self.wire_rate) or self.wire_rate)
            self._reconfigure(rate, "l16")
            params = {str(k): str(v) for k, v in (start.get("custom_parameters") or {}).items()}
            self.info = CallInfo(
                call_id=start.get("call_sid", self.stream_sid),
                provider=self.provider,
                stream_id=self.stream_sid,
                from_number=str(start.get("from", "")),
                to_number=str(start.get("to", "")),
                params=params,
            )
            return [CallStarted(self.info)]
        if ev == "dtmf":
            digit = (msg.get("dtmf") or {}).get("digit")
            return [DtmfIn(digit=str(digit))] if digit is not None else []
        if ev == "mark":
            return [MarkPlayed(name=(msg.get("mark") or {}).get("name", ""))]
        if ev == "stop":
            return [CallStopped(reason="remote_stop")]
        return []

    def _media_msg(self, payload_b64: str) -> dict[str, Any]:
        return {"event": "media", "stream_sid": self.stream_sid, "media": {"payload": payload_b64}}

    def _clear_msg(self) -> dict[str, Any]:
        return {"event": "clear", "stream_sid": self.stream_sid}

    def _mark_msg(self, name: str) -> dict[str, Any]:
        return {"event": "mark", "stream_sid": self.stream_sid, "mark": {"name": name}}
