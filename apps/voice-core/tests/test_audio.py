import numpy as np
import pytest

from voicecore.audio import FrameChunker, Resampler, mulaw_decode, mulaw_encode
from voicecore.audio.tones import tone


def _sine(freq, ms, rate, amp=0.5):
    t = np.arange(rate * ms // 1000) / rate
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype(np.int16)


def _dominant_freq(x, rate):
    x = x.astype(np.float64) * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x))
    return np.fft.rfftfreq(len(x), 1 / rate)[np.argmax(spec)]


def test_mulaw_known_values():
    assert mulaw_encode(np.array([0], dtype="<i2").tobytes()) == b"\xff"
    assert mulaw_decode(b"\xff") == np.array([0], dtype="<i2").tobytes()
    assert mulaw_decode(b"\x7f") == np.array([0], dtype="<i2").tobytes()  # negative zero
    # full-scale positive/negative
    assert np.frombuffer(mulaw_decode(b"\x80"), "<i2")[0] == 32124
    assert np.frombuffer(mulaw_decode(b"\x00"), "<i2")[0] == -32124


def test_mulaw_roundtrip_snr():
    x = _sine(440, 200, 8000)
    y = np.frombuffer(mulaw_decode(mulaw_encode(x.tobytes())), "<i2").astype(np.float64)
    snr = 10 * np.log10(np.sum(x.astype(float) ** 2) / np.sum((x - y) ** 2))
    assert snr > 30  # G.711 gives ~38 dB on a loud sine


def test_mulaw_encode_all_256_codes_roundtrip():
    codes = bytes(range(256))
    pcm = mulaw_decode(codes)
    re = mulaw_encode(pcm)
    # 0x7f and 0xff both mean zero; everything else must round-trip exactly
    for a, b in zip(codes, re):
        if a in (0x7F, 0xFF):
            assert b in (0x7F, 0xFF)
        else:
            assert a == b


@pytest.mark.parametrize("src,dst", [(8000, 16000), (16000, 8000), (24000, 16000), (22050, 16000), (16000, 16000)])
def test_resampler_preserves_tone_and_length(src, dst):
    x = _sine(440, 500, src)
    r = Resampler(src, dst)
    y = r.process(x)
    assert abs(len(y) - len(x) * dst / src) <= 2
    assert abs(_dominant_freq(y[len(y) // 4 :], dst) - 440) < 10
    # amplitude preserved within 1 dB in steady state
    mid = y[len(y) // 4 : -len(y) // 4].astype(float)
    assert 0.89 < (np.sqrt(np.mean(mid**2)) * np.sqrt(2) / (0.5 * 32767)) < 1.12


@pytest.mark.parametrize("src,dst", [(8000, 16000), (16000, 8000), (24000, 16000), (22050, 16000)])
def test_resampler_streaming_equals_oneshot(src, dst):
    x = _sine(300, 400, src)
    one = Resampler(src, dst).process(x)
    r = Resampler(src, dst)
    rng = np.random.default_rng(0)
    parts, i = [], 0
    while i < len(x):
        n = int(rng.integers(1, 400))
        parts.append(r.process(x[i : i + n]))
        i += n
    streamed = np.concatenate(parts)
    assert len(streamed) == len(one)
    assert np.max(np.abs(streamed.astype(int) - one.astype(int))) <= 1


def test_resampler_rejects_aliasing_on_downsample():
    # 6 kHz tone cannot exist at 8 kHz output (Nyquist 4 kHz): must be strongly attenuated
    x = _sine(6000, 300, 16000)
    y = Resampler(16000, 8000).process(x)[100:]
    assert np.sqrt(np.mean(y.astype(float) ** 2)) < 0.02 * 0.5 * 32767


def test_frame_chunker():
    c = FrameChunker(16000, 20)
    assert c.push(b"\x01" * 100) == []
    frames = c.push(b"\x01" * 1000)
    assert len(frames) == 1 and len(frames[0]) == 640
    assert c.pending == 460
    tail = c.flush()
    assert len(tail) == 640 and c.pending == 0
    assert c.flush() is None


def test_tone_length():
    assert len(tone(440, 100)) == 1600 * 2
