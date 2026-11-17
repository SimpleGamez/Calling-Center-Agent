"""Plivo Audio Streams (bidirectional) adapter.

STATUS: implemented from Plivo's published Audio Streaming protocol; NOT verified against a
live Plivo account. Inbound: start/media/dtmf/playedStream/stop. Outbound: playAudio,
clearAudio, checkpoint. Default encoding mu-law 8 kHz (configurable in the <Stream> XML).
"""

from __future__ import annotations

from typing import Any

from .base import CallInfo, CallStarted, CallStopped, DtmfIn, MarkPlayed, TransportEvent, WsChannel
from ._jsonws import JsonWsTransport, media_audio

_ENC = {"audio/x-mulaw": "mulaw", "audio/x-l16": "l16"}


class PlivoTransport(JsonWsTransport):
    provider = "plivo"

    def __init__(self, ws: WsChannel) -> None:
        super().__init__(ws, wire_rate=8000, wire_encoding="mulaw")
        self.stream_id = ""

    def _parse(self, msg: dict[str, Any]) -> list[TransportEvent]:
        ev = msg.get("event")
        if ev == "media":
            return media_audio(self, (msg.get("media") or {}).get("payload"))
        if ev == "start":
            start = msg.get("start") or {}
            self.stream_id = start.get("streamId", "")
            fmt = start.get("mediaFormat") or {}
            self._reconfigure(
                int(fmt.get("sampleRate", 8000) or 8000), _ENC.get(fmt.get("encoding", ""), "mulaw")
            )
            extra = msg.get("extra_headers") or start.get("extraHeaders") or {}
            params = {str(k): str(v) for k, v in extra.items()} if isinstance(extra, dict) else {}
            self.info = CallInfo(
                call_id=start.get("callId", self.stream_id),
                provider=self.provider,
                stream_id=self.stream_id,
                from_number=params.pop("from", ""),
                to_number=params.pop("to", ""),
                params=params,
            )
            return [CallStarted(self.info)]
        if ev == "dtmf":
            digit = (msg.get("dtmf") or {}).get("digit")
            return [DtmfIn(digit=str(digit))] if digit is not None else []
        if ev == "playedStream":
            return [MarkPlayed(name=msg.get("name", ""))]
        if ev == "stop":
            return [CallStopped(reason="remote_stop")]
        return []

    def _media_msg(self, payload_b64: str) -> dict[str, Any]:
        ctype = "audio/x-mulaw" if self.wire_encoding == "mulaw" else "audio/x-l16"
        return {
            "event": "playAudio",
            "media": {"contentType": ctype, "sampleRate": self.wire_rate, "payload": payload_b64},
        }

    def _clear_msg(self) -> dict[str, Any]:
        return {"event": "clearAudio", "streamId": self.stream_id}

    def _mark_msg(self, name: str) -> dict[str, Any]:
        return {"event": "checkpoint", "streamId": self.stream_id, "name": name}
