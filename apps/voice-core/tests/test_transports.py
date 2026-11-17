import asyncio
import base64
import json

import numpy as np

from voicecore.audio import mulaw_encode
from voicecore.audio.tones import tone
from voicecore.transport import (
    AudioIn,
    CallStarted,
    CallStopped,
    DtmfIn,
    ExotelTransport,
    GenericWsTransport,
    MarkPlayed,
    PlivoTransport,
    TwilioTransport,
)
from voicecore.transport.twilio import connect_stream_twiml, validate_twilio_signature


class FakeWs:
    def __init__(self, inbound):
        self.inbound = list(inbound)
        self.sent: list = []
        self.closed = False

    async def recv(self):
        await asyncio.sleep(0)
        if not self.inbound:
            return None
        m = self.inbound.pop(0)
        return m if isinstance(m, (bytes, str)) else json.dumps(m)

    async def send_text(self, d):
        self.sent.append(json.loads(d))

    async def send_bytes(self, d):
        self.sent.append(d)

    async def close(self, code=1000):
        self.closed = True


async def _collect(t):
    return [e async for e in t.events()]


def _mulaw_b64(ms=20):
    pcm8k = tone(440, ms, rate=8000)
    return base64.b64encode(mulaw_encode(pcm8k)).decode()


async def test_twilio_parse_and_send():
    ws = FakeWs(
        [
            {"event": "connected", "protocol": "Call", "version": "1.0.0"},
            {
                "event": "start",
                "streamSid": "MZ1",
                "start": {
                    "streamSid": "MZ1",
                    "callSid": "CA1",
                    "customParameters": {"from": "+15550001", "to": "+15550002", "tenant": "demo-bank"},
                },
            },
            {"event": "media", "streamSid": "MZ1", "media": {"track": "inbound", "payload": _mulaw_b64()}},
            {"event": "dtmf", "streamSid": "MZ1", "dtmf": {"track": "inbound_track", "digit": "5"}},
            {"event": "mark", "streamSid": "MZ1", "mark": {"name": "m1"}},
            {"event": "stop", "streamSid": "MZ1"},
            {"event": "media", "media": {"payload": _mulaw_b64()}},  # after stop: ignored
        ]
    )
    t = TwilioTransport(ws)
    evs = await _collect(t)
    kinds = [type(e) for e in evs]
    assert kinds == [CallStarted, AudioIn, DtmfIn, MarkPlayed, CallStopped]
    info = evs[0].info
    assert (info.call_id, info.from_number, info.to_number, info.params) == ("CA1", "+15550001", "+15550002", {"tenant": "demo-bank"})
    assert len(evs[1].pcm) == 640  # 20 ms @ 16 kHz PCM16
    assert evs[2].digit == "5" and evs[3].name == "m1"

    t.closed = False
    await t.send_audio(tone(440, 20))
    await t.clear()
    await t.send_mark("x")
    media, clear, mark = ws.sent
    assert media["event"] == "media" and media["streamSid"] == "MZ1"
    assert len(base64.b64decode(media["media"]["payload"])) == 160  # 20 ms mu-law 8 kHz
    assert clear == {"event": "clear", "streamSid": "MZ1"}
    assert mark == {"event": "mark", "streamSid": "MZ1", "mark": {"name": "x"}}


async def test_twilio_ignores_outbound_track():
    ws = FakeWs([{"event": "start", "start": {"callSid": "CA"}}, {"event": "media", "media": {"track": "outbound", "payload": _mulaw_b64()}}])
    evs = await _collect(TwilioTransport(ws))
    assert [type(e) for e in evs] == [CallStarted, CallStopped]


async def test_exotel_l16_roundtrip():
    pcm8k = tone(440, 20, rate=8000)
    ws = FakeWs(
        [
            {"event": "start", "stream_sid": "S1", "start": {"call_sid": "C1", "from": "0801", "to": "0802", "media_format": {"encoding": "base64", "sample_rate": "8000"}}},
            {"event": "media", "stream_sid": "S1", "media": {"payload": base64.b64encode(pcm8k).decode()}},
            {"event": "stop", "stream_sid": "S1"},
        ]
    )
    t = ExotelTransport(ws)
    evs = await _collect(t)
    assert [type(e) for e in evs] == [CallStarted, AudioIn, CallStopped]
    assert evs[0].info.call_id == "C1" and evs[0].info.from_number == "0801"
    assert len(evs[1].pcm) == 640
    t.closed = False
    await t.send_audio(tone(440, 20))
    assert ws.sent[0]["stream_sid"] == "S1" and len(base64.b64decode(ws.sent[0]["media"]["payload"])) == 320


async def test_plivo_messages():
    ws = FakeWs(
        [
            {"event": "start", "start": {"callId": "P1", "streamId": "ST1", "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000}}},
            {"event": "media", "media": {"payload": _mulaw_b64()}},
            {"event": "playedStream", "name": "cp1"},
            {"event": "stop"},
        ]
    )
    t = PlivoTransport(ws)
    evs = await _collect(t)
    assert [type(e) for e in evs] == [CallStarted, AudioIn, MarkPlayed, CallStopped]
    t.closed = False
    await t.send_audio(tone(440, 20))
    await t.clear()
    await t.send_mark("cp2")
    assert ws.sent[0]["event"] == "playAudio" and ws.sent[0]["media"]["contentType"] == "audio/x-mulaw"
    assert ws.sent[1] == {"event": "clearAudio", "streamId": "ST1"}
    assert ws.sent[2] == {"event": "checkpoint", "streamId": "ST1", "name": "cp2"}


async def test_generic_ws_8k_negotiation():
    pcm8k = tone(440, 40, rate=8000)
    ws = FakeWs([{"type": "start", "call_id": "g1", "sample_rate": 8000, "params": {"tenant": "t"}}, pcm8k, {"type": "dtmf", "digit": "#"}, {"type": "stop"}])
    t = GenericWsTransport(ws)
    evs = await _collect(t)
    assert [type(e) for e in evs] == [CallStarted, AudioIn, DtmfIn, CallStopped]
    assert evs[0].info.params == {"tenant": "t"}
    assert abs(len(evs[1].pcm) - 1280) <= 4
    t.closed = False
    await t.send_audio(tone(440, 20))
    assert abs(len(ws.sent[0]) - 320) <= 4


async def test_generic_ws_implicit_start_on_binary():
    ws = FakeWs([b"\x00\x00" * 320])
    evs = await _collect(GenericWsTransport(ws))
    assert [type(e) for e in evs] == [CallStarted, AudioIn, CallStopped]


def test_twiml_escapes_params():
    xml = connect_stream_twiml("wss://h/s", {"a": 'x"<y'})
    assert 'value="x&quot;&lt;y"' in xml and "<Connect><Stream url=\"wss://h/s\">" in xml


def test_twilio_signature():
    # Example from Twilio's security docs
    token = "12345"
    url = "https://mycompany.com/myapp.php?foo=1&bar=2"
    params = {"CallSid": "CA1234567890ABCDE", "Caller": "+12349013030", "Digits": "1234", "From": "+12349013030", "To": "+18005551212"}
    assert validate_twilio_signature(token, url, params, "0/KCTR6DLpKmkAf8muzZqo1nDgQ=")
    assert not validate_twilio_signature(token, url, params, "bad")
