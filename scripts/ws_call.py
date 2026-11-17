"""Place a test call over the generic websocket protocol, over a real network socket.

    python scripts/ws_call.py --url ws://localhost:8080/telephony/ws --wav in.wav --out reply.wav
    python scripts/ws_call.py --tone 440 --seconds 2          # no wav needed

Streams 16 kHz PCM16 in real time (20 ms frames), records everything the agent sends back,
prints first-audio latency, and writes the reply WAV.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "voice-core" / "src"))
from voicecore.audio import Resampler  # noqa: E402

RATE = 16000
FRAME = RATE // 50 * 2


def load_audio(args) -> bytes:
    if args.wav:
        with wave.open(args.wav, "rb") as w:
            assert w.getsampwidth() == 2, "16-bit WAV required"
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
            if w.getnchannels() > 1:
                x = x.reshape(-1, w.getnchannels()).mean(axis=1).astype(np.int16)
            return Resampler(w.getframerate(), RATE).process(x).tobytes()
    t = np.arange(int(RATE * args.seconds)) / RATE
    return (np.sin(2 * np.pi * args.tone * t) * 8000).astype("<i2").tobytes()


async def run(args) -> int:
    audio = load_audio(args)
    received = bytearray()
    events: list[dict] = []
    first_audio_at = None
    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "call_id": f"cli-{int(time.time())}", "sample_rate": RATE, "params": {"tenant": args.tenant}}))
        t0 = time.monotonic()

        async def reader():
            nonlocal first_audio_at
            async for m in ws:
                if isinstance(m, bytes):
                    if first_audio_at is None:
                        first_audio_at = time.monotonic() - t0
                    received.extend(m)
                else:
                    ev = json.loads(m)
                    events.append(ev)
                    if ev.get("type") == "hangup":
                        return

        rt = asyncio.create_task(reader())
        for i in range(0, len(audio), FRAME):
            await ws.send(audio[i : i + FRAME])
            await asyncio.sleep(0.02)
        await asyncio.sleep(args.linger)
        try:
            await ws.send(json.dumps({"type": "stop"}))
        except websockets.ConnectionClosed:
            pass
        rt.cancel()
    if args.out:
        with wave.open(args.out, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(bytes(received))
    print(json.dumps({
        "sent_s": round(len(audio) / 2 / RATE, 2),
        "received_s": round(len(received) / 2 / RATE, 2),
        "first_audio_s": None if first_audio_at is None else round(first_audio_at, 3),
        "control_events": [e.get("type") for e in events],
    }))
    return 0 if received else 1


def _refusal_reason(url: str) -> str:
    import urllib.error
    import urllib.request
    from urllib.parse import urlparse

    u = urlparse(url)
    try:
        urllib.request.urlopen(f"http://{u.hostname}:{u.port or 80}/readyz", timeout=5)
        return "server refused the connection (check the token / server log)"
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode()).get("reason") or f"HTTP {e.code}"
        except ValueError:
            return f"HTTP {e.code}"
    except OSError as e:
        return str(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8080/telephony/ws")
    ap.add_argument("--wav")
    ap.add_argument("--tone", type=float, default=440.0)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--linger", type=float, default=1.0, help="seconds to keep listening after sending")
    ap.add_argument("--tenant", default="")
    ap.add_argument("--out")
    args = ap.parse_args()
    try:
        sys.exit(asyncio.run(run(args)))
    except websockets.InvalidStatus as e:
        print(f"CALL REFUSED (HTTP {e.response.status_code}): {_refusal_reason(args.url)}")
        print("The resource guard refuses new calls while the machine has less than its reserved headroom free.")
        print("Close some apps, or lower the reserve for this session, e.g.  set VC_RESERVE_RAM=0.15  then restart the server.")
        sys.exit(3)
    except OSError as e:
        print(f"Could not connect to {args.url}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
