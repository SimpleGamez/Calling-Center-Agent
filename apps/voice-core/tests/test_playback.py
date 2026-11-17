import asyncio

from voicecore.audio.tones import tone
from voicecore.gateway import PlaybackBuffer


class Sink:
    def __init__(self):
        self.frames: list[tuple[float, bytes]] = []
        self.clears = 0
        self.marks: list[str] = []

    async def send(self, b: bytes):
        self.frames.append((asyncio.get_running_loop().time(), b))

    async def clear(self):
        self.clears += 1

    async def mark(self, name: str):
        self.marks.append(name)


async def test_paced_in_real_time():
    sink = Sink()
    pb = PlaybackBuffer(sink.send, sink.clear, sink.mark, lead_ms=60)
    pb.start()
    t0 = asyncio.get_running_loop().time()
    pb.enqueue(tone(440, 600))  # 30 frames
    pb.end_segment()
    await pb.wait_idle(timeout=3)
    await pb.stop()
    assert len(sink.frames) == 30
    span = sink.frames[-1][0] - t0
    # last frame is sent ~lead before its play time: 600ms - 20ms - 60ms lead ≈ 520ms
    assert 0.40 < span < 0.75, span
    # never more than lead + one frame ahead of real time
    for i, (ts, _) in enumerate(sink.frames):
        assert ts >= t0 + i * 0.020 - 0.060 - 0.025


async def test_flush_drops_queue_and_clears_provider():
    sink = Sink()
    pb = PlaybackBuffer(sink.send, sink.clear, sink.mark, lead_ms=100)
    played = []
    pb.on_mark_played = played.append
    pb.start()
    pb.enqueue(tone(440, 2000))
    pb.mark("end-of-utterance")
    await asyncio.sleep(0.3)
    res = await pb.flush()
    sent_at_flush = len(sink.frames)
    await asyncio.sleep(0.2)
    await pb.stop()
    assert sink.clears == 1
    assert len(sink.frames) == sent_at_flush  # nothing sent after flush
    assert res.dropped_ms > 1400
    assert 0 < res.inflight_ms <= 130
    assert "end-of-utterance" in res.interrupted_marks
    assert played == []
    assert res.flush_latency_ms < 10
    assert not pb.is_playing


async def test_marks_fire_at_play_time():
    sink = Sink()
    pb = PlaybackBuffer(sink.send, sink.clear, sink.mark, lead_ms=100)
    fired: list[tuple[str, float]] = []
    loop = asyncio.get_running_loop()
    pb.on_mark_played = lambda n: fired.append((n, loop.time()))
    pb.start()
    t0 = loop.time()
    pb.enqueue(tone(440, 300))
    pb.mark("m1")
    await pb.wait_idle(timeout=2)
    await asyncio.sleep(0.05)
    await pb.stop()
    assert sink.marks == ["m1"]
    assert fired and fired[0][0] == "m1"
    assert 0.27 < fired[0][1] - t0 < 0.40


async def test_residual_released_on_stall():
    sink = Sink()
    pb = PlaybackBuffer(sink.send, sink.clear, sink.mark)
    pb.start()
    pb.enqueue(b"\x01\x00" * 100)  # less than one frame, no end_segment
    await asyncio.sleep(0.15)
    await pb.stop()
    assert len(sink.frames) == 1 and len(sink.frames[0][1]) == 640
    assert pb.underruns == 1
