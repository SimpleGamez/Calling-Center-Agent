"""Agent pipeline end to end with fake engines, over the real websocket transport."""

import json
import time

from fastapi.testclient import TestClient

from voicecore.audio.tones import silence, tone
from voicecore.config import Settings
from voicecore.pipelines import AgentConfig
from voicecore.resources import GpuInfo, HardwareInfo, ResourceBudget, ResourceMonitor, Sample
from voicecore.server import create_app
from voicecore.speech.fakes import FakeASR, FakeLLM, FakeTTS
from voicecore.speech.host import SpeechHost

LAPTOP = HardwareInfo(12, 8, 16109, [GpuInfo(0, "RTX 3050", 4096)])


def _monitor(avail=8000):
    s = Sample(cpu_pct=10, ram_available_mb=avail, proc_rss_mb=100, proc_cpu_pct=1, vram_used_mb=200, vram_total_mb=4096)
    return ResourceMonitor(ResourceBudget.from_hardware(LAPTOP), sampler=lambda: s, interval_s=60)


def _cfg(**kw):
    c = AgentConfig.load()
    c.vad = {"end_silence_ms": 300, "min_speech_ms": 100, "preroll_ms": 400}
    c.filler_after_ms = 5000
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _app(asr, llm, tts, cfg=None, settings=None, monitor=None):
    settings = settings or Settings(log_json=False, pipeline="agent", resource_guard=False, profile_data={})
    monitor = monitor or _monitor()
    cfg = cfg or _cfg()
    host = SpeechHost.with_engines(settings, monitor, asr, llm, tts, phrases=cfg.phrases())
    return create_app(settings, monitor=monitor, host=host, agent_config=cfg)


def _ready(c, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if c.get("/readyz").status_code == 200:
            return
        time.sleep(0.02)
    raise AssertionError(f"not ready: {c.get('/readyz').json()}")


def _drain(ws, until, timeout=8.0):
    """Collect messages until predicate(msgs) or timeout."""
    msgs, t0 = [], time.monotonic()
    while time.monotonic() - t0 < timeout:
        m = ws.receive()
        if m["type"] == "websocket.close":
            msgs.append({"closed": True})
            break
        if m.get("bytes") is not None:
            msgs.append({"audio": len(m["bytes"])})
        elif m.get("text"):
            msgs.append(json.loads(m["text"]))
        if until(msgs):
            break
    return msgs


def _listening(msgs):
    return any(m.get("kind") == "state" and m.get("state") == "listening" for m in msgs)


def _events(msgs, kind):
    return [m for m in msgs if m.get("type") == "event" and m.get("kind") == kind]


def test_agent_full_turn_with_metrics():
    asr = FakeASR(["where is my order"])
    llm = FakeLLM(["I can't check orders right now, sorry. Can I take a message?"], ttft_s=0.05)
    tts = FakeTTS(delay_s=0.03)
    app = _app(asr, llm, tts)
    with TestClient(app) as c:
        _ready(c)
        with c.websocket_connect("/telephony/ws") as ws:
            ws.send_text(json.dumps({"type": "start", "call_id": "agent-1", "sample_rate": 16000}))
            greet = _drain(ws, _listening)
            assert _events(greet, "agent_text")[0]["text"].startswith("Hello, you're speaking with an automated AI assistant")
            ws.send_bytes(silence(400) + tone(300, 700, amp=0.3) + silence(600))
            msgs = _drain(ws, lambda ms: any(m.get("kind") == "turn_metrics" for m in ms), timeout=10)
            ws.send_text(json.dumps({"type": "stop"}))
    finals = [e for e in _events(msgs, "transcript") if e["final"]]
    assert finals and finals[0]["text"] == "where is my order"
    assert _events(msgs, "agent_text")[0]["text"].startswith("I can't check orders right now")
    m = _events(msgs, "turn_metrics")[0]
    for k in ("asr_final_ms", "llm_ttft_ms", "llm_first_clause_ms", "tts_first_ms", "reply_ready_ms", "first_audio_ms", "from_eot_ms"):
        assert m[k] is not None and m[k] >= 0, k
    assert m["llm_ttft_ms"] >= 45  # fake LLM's 50 ms TTFT is measured
    assert m["first_audio_ms"] >= m["from_eot_ms"]  # end-of-speech precedes the EOT decision
    assert m["clauses"] == 2 and tts.texts[-2:] == ["I can't check orders right now, sorry.", "Can I take a message?"]
    assert any("audio" in x for x in msgs)
    # LLM saw the system prompt and the caller's words wrapped as data
    sent = llm.calls[0]
    assert sent[0]["role"] == "system" and sent[-1]["content"] == "<caller>where is my order</caller>"


def test_agent_ignores_noise_and_reports_latency_stats():
    asr = FakeASR(["hello"])
    app = _app(asr, FakeLLM(["Hi there."]), FakeTTS())
    with TestClient(app) as c:
        _ready(c)
        with c.websocket_connect("/telephony/ws") as ws:
            ws.send_text(json.dumps({"type": "start", "call_id": "agent-2", "sample_rate": 16000}))
            _drain(ws, _listening)
            ws.send_bytes(silence(300) + tone(300, 60, amp=0.3) + silence(500))  # click: not speech
            ws.send_bytes(tone(300, 600, amp=0.3) + silence(500))
            msgs = _drain(ws, lambda ms: any(m.get("kind") == "turn_metrics" for m in ms), timeout=10)
            ws.send_text(json.dumps({"type": "stop"}))
        assert asr.utterances == 1
        assert len(_events(msgs, "turn_metrics")) == 1
        for _ in range(50):
            stats = c.get("/metrics/latency").json()
            if stats["turns"]:
                break
            time.sleep(0.05)
        assert stats["turns"] == 1 and stats["first_audio_ms"]["p50"] is not None
        detail = c.get("/calls/agent-2").json()
        assert detail["turns"][0]["user_text"] == "hello"


def test_filler_plays_when_llm_is_slow():
    cfg = _cfg(filler_after_ms=400)
    app = _app(FakeASR(["question"]), FakeLLM(["Here is the answer."], ttft_s=1.2), FakeTTS(), cfg=cfg)
    with TestClient(app) as c:
        _ready(c)
        with c.websocket_connect("/telephony/ws") as ws:
            ws.send_text(json.dumps({"type": "start", "call_id": "agent-3", "sample_rate": 16000}))
            _drain(ws, _listening)
            ws.send_bytes(tone(300, 600, amp=0.3) + silence(500))
            msgs = _drain(ws, lambda ms: any(m.get("kind") == "turn_metrics" for m in ms), timeout=10)
            ws.send_text(json.dumps({"type": "stop"}))
    m = _events(msgs, "turn_metrics")[0]
    assert m["filler_used"] is True
    assert m["first_audio_ms"] < m["reply_ready_ms"]  # filler masked the slow LLM


def test_calls_refused_until_models_ready_and_host_waits_for_ram():
    settings = Settings(log_json=False, pipeline="agent", resource_guard=True, monitor_interval_s=60, model_load_retry_s=0.05,
                        profile_data={"models": {"llm": {"ram_mb": 3000, "vram_mb": 1000}}})
    mon = _monitor(avail=4000)  # 4000 - 3000 < 3221 reserve -> must wait
    host = SpeechHost(settings, mon, phrases=[])
    app = create_app(settings, monitor=mon, host=host, agent_config=_cfg())
    with TestClient(app) as c:
        for _ in range(100):
            if host.state == "waiting_for_resources":
                break
            time.sleep(0.02)
        assert host.state == "waiting_for_resources" and "llm" in host.detail
        r = c.get("/readyz")
        assert r.status_code == 503 and "agent models not ready" in r.json()["reason"]
        assert "<Hangup/>" in c.post("/telephony/twilio/voice", data={"CallSid": "CA1"}).text


def test_fake_engines_mode_boots_ready():
    settings = Settings(log_json=False, pipeline="agent", engines="fake", resource_guard=False, profile_data={})
    app = create_app(settings, monitor=_monitor(), agent_config=_cfg())
    with TestClient(app) as c:
        for _ in range(100):
            if c.get("/readyz").status_code == 200:
                break
            time.sleep(0.02)
        r = c.get("/readyz").json()
        assert r["ready"] and r["speech"]["state"] == "ready" and r["speech"]["engines"]["llm"] == "fake-llm"
