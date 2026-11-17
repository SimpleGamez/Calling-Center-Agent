"""Twilio Media Streams adapter (bidirectional <Connect><Stream>).

Wire format (Twilio docs, "Media Streams - WebSocket Messages"):
  inbound:  connected | start | media | dtmf | mark | stop    (audio: base64 mu-law 8 kHz)
  outbound: media | mark | clear                              (keyed by streamSid)
Hang-up: closing the socket ends <Connect>; with no TwiML after it, the call ends.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any
from xml.sax.saxutils import escape


from .base import CallInfo, CallStarted, CallStopped, DtmfIn, MarkPlayed, TransportEvent, WsChannel
from ._jsonws import JsonWsTransport, media_audio


def _attr(v: str) -> str:
    return '"' + escape(v, {'"': "&quot;"}) + '"'


class TwilioTransport(JsonWsTransport):
    provider = "twilio"

    def __init__(self, ws: WsChannel) -> None:
        super().__init__(ws, wire_rate=8000, wire_encoding="mulaw")
        self.stream_sid = ""

    def _parse(self, msg: dict[str, Any]) -> list[TransportEvent]:
        ev = msg.get("event")
        if ev == "media":
            media = msg.get("media") or {}
            if media.get("track", "inbound") not in ("inbound", "inbound_track"):
                return []
            return media_audio(self, media.get("payload"))
        if ev == "start":
            start = msg.get("start") or {}
            self.stream_sid = msg.get("streamSid") or start.get("streamSid", "")
            params = {str(k): str(v) for k, v in (start.get("customParameters") or {}).items()}
            self.info = CallInfo(
                call_id=start.get("callSid", self.stream_sid),
                provider=self.provider,
                stream_id=self.stream_sid,
                from_number=params.pop("from", ""),
                to_number=params.pop("to", ""),
                direction=params.pop("direction", "inbound"),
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
        return []  # "connected" and unknown events

    def _media_msg(self, payload_b64: str) -> dict[str, Any]:
        return {"event": "media", "streamSid": self.stream_sid, "media": {"payload": payload_b64}}

    def _clear_msg(self) -> dict[str, Any]:
        return {"event": "clear", "streamSid": self.stream_sid}

    def _mark_msg(self, name: str) -> dict[str, Any]:
        return {"event": "mark", "streamSid": self.stream_sid, "mark": {"name": name}}


def connect_stream_twiml(ws_url: str, params: dict[str, str] | None = None) -> str:
    """TwiML that answers the call and opens a bidirectional media stream."""
    p = "".join(
        f"<Parameter name={_attr(k)} value={_attr(v)} />" for k, v in (params or {}).items()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Connect><Stream url={_attr(ws_url)}>{p}</Stream></Connect></Response>"
    )


def say_hangup_twiml(text: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><Response><Say>{escape(text)}</Say><Hangup/></Response>'


def validate_twilio_signature(auth_token: str, url: str, params: dict[str, str], signature: str) -> bool:
    """X-Twilio-Signature check: base64(HMAC-SHA1(token, url + sorted(k+v)))."""
    data = url + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()
    expected = base64.b64encode(digest).decode()
    return hmac.compare_digest(expected, signature or "")
