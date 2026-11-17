"""Generic websocket transport: raw PCM16 binary frames + JSON control.

This is the native protocol for: the caller simulator, the browser softphone, the
SIP/WebRTC bridge workers (LiveKit SIP / FreeSWITCH mod_audio_stream / any SBC that can
fork audio to a websocket), and local testing.

Client -> server
  text  {"type":"start","call_id":"..","from":"..","to":"..","sample_rate":16000,
         "direction":"inbound","params":{"tenant":"demo-bank"}}
  bin   PCM16LE mono at the negotiated sample_rate (any chunk size)
  text  {"type":"dtmf","digit":"5"} | {"type":"mark","name":".."} (played ack) | {"type":"stop"}
Server -> client
  bin   PCM16LE mono at the negotiated sample_rate (paced in real time)
  text  {"type":"clear"} | {"type":"mark","name":".."} | {"type":"hangup","reason":".."}
        | {"type":"event", ...} (optional transcript/debug events)
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ..audio import INTERNAL_RATE, Resampler
from .base import (
    AudioIn,
    CallInfo,
    CallStarted,
    CallStopped,
    DtmfIn,
    MarkPlayed,
    Transport,
    TransportEvent,
    WsChannel,
)


class GenericWsTransport(Transport):
    provider = "ws"

    def __init__(self, ws: WsChannel) -> None:
        super().__init__()
        self.ws = ws
        self.wire_rate = INTERNAL_RATE
        self._up = Resampler(INTERNAL_RATE, INTERNAL_RATE)
        self._down = Resampler(INTERNAL_RATE, INTERNAL_RATE)
        self._started = False

    async def events(self) -> AsyncIterator[TransportEvent]:
        while not self.closed:
            raw = await self.ws.recv()
            if raw is None:
                self.closed = True
                yield CallStopped(reason="socket_closed")
                return
            if isinstance(raw, bytes):
                if not self._started:
                    # implicit start with defaults
                    yield self._start({})
                if raw:
                    yield AudioIn(pcm=self._up.process_bytes(raw))
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = msg.get("type")
            if t == "start" and not self._started:
                yield self._start(msg)
            elif t == "dtmf" and msg.get("digit") is not None:
                yield DtmfIn(digit=str(msg["digit"]))
            elif t == "mark":
                yield MarkPlayed(name=str(msg.get("name", "")))
            elif t == "stop":
                self.closed = True
                yield CallStopped(reason=str(msg.get("reason", "remote_stop")))
                return

    def _start(self, msg: dict[str, Any]) -> CallStarted:
        self._started = True
        rate = int(msg.get("sample_rate", INTERNAL_RATE))
        self.wire_rate = rate
        self._up = Resampler(rate, INTERNAL_RATE)
        self._down = Resampler(INTERNAL_RATE, rate)
        params = {str(k): str(v) for k, v in (msg.get("params") or {}).items()}
        self.info = CallInfo(
            call_id=str(msg.get("call_id") or uuid.uuid4().hex),
            provider=self.provider,
            from_number=str(msg.get("from", "")),
            to_number=str(msg.get("to", "")),
            direction=str(msg.get("direction", "inbound")),
            params=params,
        )
        return CallStarted(self.info)

    async def send_audio(self, pcm: bytes) -> None:
        if not self.closed:
            await self.ws.send_bytes(self._down.process_bytes(pcm))

    async def clear(self) -> None:
        if not self.closed:
            await self.ws.send_text(json.dumps({"type": "clear"}))

    async def send_mark(self, name: str) -> None:
        if self.closed:
            return
        await self.ws.send_text(json.dumps({"type": "mark", "name": name}))

    async def send_event(self, payload: dict[str, Any]) -> None:
        if not self.closed:
            await self.ws.send_text(json.dumps({"type": "event", **payload}))

    async def hangup(self, reason: str = "agent_hangup") -> None:
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps({"type": "hangup", "reason": reason}))
        finally:
            self.closed = True
            await self.ws.close()
