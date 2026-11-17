"""End-to-end: fake provider clients speak each wire protocol to the real FastAPI app."""

import base64
import json
import time

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect
from fastapi.testclient import TestClient

from voicecore.audio import mulaw_decode, mulaw_encode
from voicecore.audio.tones import tone
from voicecore.config import Settings
from voicecore.gateway import stream_token
from voicecore.server import create_app


def _app(**kw):
    kw.setdefault("resource_guard", False)  # admission control is tested in test_resources.py
    return create_app(Settings(log_json=False, pipeline="echo", **kw))


def _dominant(x, rate):
    x = x.astype(float) * np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / rate)[np.argmax(np.abs(np.fft.rfft(x)))]


def test_health_and_twiml():
    c = TestClient(_app(public_base_url="https://voice.example.com"))
    assert c.get("/healthz").json() == {"status": "ok"}
    assert c.get("/readyz").json()["ready"] is True
    r = c.post("/telephony/twilio/voice?tenant=demo-bank", data={"CallSid": "CA1", "From": "+1", "To": "+2"})
    assert r.status_code == 200
    assert 'url="wss://voice.example.com/telephony/twilio/stream"' in r.text
    assert 'name="tenant" value="demo-bank"' in r.text


def test_twilio_webhook_signature_enforced():
    c = TestClient(_app(twilio_auth_token="secret"))
    assert c.post("/telephony/twilio/voice", data={"CallSid": "CA1"}).status_code == 403


def test_twilio_echo_call_end_to_end():
    c = TestClient(_app())
    sent_pcm8k = tone(440, 600, rate=8000)
    with c.websocket_connect("/telephony/twilio/stream") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({"event": "start", "streamSid": "MZ9", "start": {"streamSid": "MZ9", "callSid": "CA9", "customParameters": {}}})
        for i in range(0, len(sent_pcm8k), 320):  # 20 ms frames
            payload = base64.b64encode(mulaw_encode(sent_pcm8k[i : i + 320])).decode()
            ws.send_json({"event": "media", "streamSid": "MZ9", "media": {"track": "inbound", "payload": payload}})
        got, marks, t0 = bytearray(), [], time.monotonic()
        # beep (150 ms) + gap (60 ms) + echo (600 ms) ≈ 810 ms of audio
        while len(got) < 8000 * 0.78 * 2 and time.monotonic() - t0 < 5:
            msg = ws.receive_json()
            assert msg["streamSid"] == "MZ9"
            if msg["event"] == "media":
                got += mulaw_decode(base64.b64decode(msg["media"]["payload"]))
            elif msg["event"] == "mark":
                marks.append(msg["mark"]["name"])
        elapsed = time.monotonic() - t0
        ws.send_json({"event": "stop", "streamSid": "MZ9"})
    pcm = np.frombuffer(bytes(got), "<i2")
    assert "ready" in marks
    assert abs(_dominant(pcm[: int(0.14 * 8000)], 8000) - 880) < 15  # ready beep
    echo = pcm[int(0.25 * 8000) : int(0.75 * 8000)]
    assert abs(_dominant(echo, 8000) - 440) < 10  # our tone came back
    assert np.sqrt(np.mean(echo.astype(float) ** 2)) > 3000
    assert elapsed > 0.5  # paced, not dumped instantly


def test_generic_ws_echo_flush_and_hangup():
    app = _app()
    c = TestClient(app)
    with c.websocket_connect("/telephony/ws") as ws:
        ws.send_text(json.dumps({"type": "start", "call_id": "sim-1", "sample_rate": 16000}))
        ws.send_bytes(tone(440, 2000))
        # read beep + some echo, then interrupt
        first = ws.receive()
        assert first.get("bytes") or first.get("text")
        assert c.get("/calls").json()["calls"][0]["call_id"] == "sim-1"
        ws.send_text(json.dumps({"type": "dtmf", "digit": "#"}))
        saw_clear = False
        for _ in range(400):
            m = ws.receive()
            if m.get("text") and json.loads(m["text"])["type"] == "clear":
                saw_clear = True
                break
        assert saw_clear
        ws.send_text(json.dumps({"type": "dtmf", "digit": "*"}))
        for _ in range(400):
            m = ws.receive()
            if m["type"] == "websocket.close" or (m.get("text") and json.loads(m["text"])["type"] == "hangup"):
                break
        else:
            raise AssertionError("no hangup")
    # registry cleaned up
    for _ in range(50):
        if not c.get("/calls").json()["calls"]:
            break
        time.sleep(0.02)
    assert c.get("/calls").json()["calls"] == []


def test_stream_token_required_when_secret_set():
    c = TestClient(_app(stream_secret="s3"))
    with c.websocket_connect("/telephony/twilio/stream") as ws:
        ws.send_json({"event": "start", "start": {"callSid": "CA1", "customParameters": {"token": "wrong"}}})
        m = ws.receive()
        assert m["type"] == "websocket.close"
    with c.websocket_connect("/telephony/twilio/stream") as ws:
        tok = stream_token("s3", "CA2")
        ws.send_json({"event": "start", "streamSid": "MZ", "start": {"callSid": "CA2", "customParameters": {"token": tok}}})
        m = ws.receive_json()
        assert m["event"] in ("media", "mark")
        ws.send_json({"event": "stop"})


def test_generic_ws_token_and_capacity():
    c = TestClient(_app(ws_token="tk"))
    with pytest.raises(WebSocketDisconnect) as ei:
        with c.websocket_connect("/telephony/ws?token=bad"):
            pass
    assert ei.value.code == 1008
    c2 = TestClient(_app(max_concurrent_calls=0))
    assert c2.get("/readyz").status_code == 503


def test_browser_ui_served():
    c = TestClient(_app())
    r = c.get("/ui")
    assert r.status_code == 200 and "Agent Test Phone" in r.text and "/telephony/ws" in r.text
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui"
    assert TestClient(_app(ui_enabled=False)).get("/ui").status_code == 404
