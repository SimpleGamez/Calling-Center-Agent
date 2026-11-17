"""End-to-end conversation smoke test against a running server (real socket, real-time audio).

    python scripts/agent_smoke.py                                   # default synthetic utterances
    python scripts/agent_smoke.py --wav a.wav --wav b.wav --out data/smoke

Behaves like a phone line: streams 20 ms frames continuously (silence between utterances),
speaks each utterance once the agent is listening, waits for the turn to finish, and prints the
per-turn latency the server measured. Writes the agent's audio to <out>/agent.wav.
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

ROOT = Path(__file__).resolve().parents[1]
RATE, FRAME = 16000, 640
DEFAULT = ["en-00", "en-01", "en-09", "hi-00", "en-06"]


def load(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: need 16 kHz mono 16-bit"
        return w.readframes(w.getnframes())


async def run(args) -> int:
    wavs = [Path(p) for p in args.wav] or [ROOT / "bench" / "audio" / "synth" / f"{n}.wav" for n in DEFAULT]
    utterances = [(p.stem, load(p)) for p in wavs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    agent_audio = bytearray()
    state = {"listening": asyncio.Event(), "turn_done": asyncio.Event(), "closed": False}
    turns, log = [], []
    silence = b"\x00" * FRAME

    async with websockets.connect(args.url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "start", "call_id": f"smoke-{int(time.time())}", "sample_rate": RATE}))
        queue: asyncio.Queue[bytes] = asyncio.Queue()

        async def sender():  # continuous real-time line
            t0 = time.perf_counter()
            n = 0
            while not state["closed"]:
                frame = queue.get_nowait() if not queue.empty() else silence
                await ws.send(frame)
                n += 1
                await asyncio.sleep(max(0.0, t0 + n * 0.02 - time.perf_counter()))

        async def reader():
            async for m in ws:
                if isinstance(m, bytes):
                    agent_audio.extend(m)
                    continue
                ev = json.loads(m)
                if ev.get("type") == "hangup":
                    break
                if ev.get("type") != "event":
                    continue
                k = ev.get("kind")
                if k == "state" and ev.get("state") == "listening":
                    state["listening"].set()
                elif k == "transcript" and ev.get("final"):
                    log.append(f"  caller (ASR): {ev['text']}")
                elif k == "agent_text":
                    log.append(f"  agent       : {ev['text']}")
                elif k == "turn_metrics":
                    turns.append(ev)
                    state["turn_done"].set()
            state["closed"] = True

        tasks = [asyncio.create_task(sender()), asyncio.create_task(reader())]
        try:
            await asyncio.wait_for(state["listening"].wait(), 30)
            for name, pcm in utterances:
                await asyncio.sleep(0.5)
                state["turn_done"].clear()
                print(f"> speaking {name} ({len(pcm) / 2 / RATE:.1f} s)", flush=True)
                for i in range(0, len(pcm), FRAME):
                    queue.put_nowait(pcm[i : i + FRAME].ljust(FRAME, b"\x00"))
                await asyncio.wait_for(state["turn_done"].wait(), args.turn_timeout)
                state["listening"].clear()
                await asyncio.wait_for(state["listening"].wait(), 60)
        except asyncio.TimeoutError:
            print("TIMEOUT waiting for the agent (is VC_PIPELINE=agent and /readyz ready?)")
        finally:
            state["closed"] = True
            try:
                await ws.send(json.dumps({"type": "stop"}))
            except websockets.ConnectionClosed:
                pass
            for t in tasks:
                t.cancel()

    with wave.open(str(out / "agent.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(bytes(agent_audio))
    print("\n".join(log))
    cols = ["turn", "first_audio_ms", "from_eot_ms", "asr_final_ms", "llm_ttft_ms", "llm_first_clause_ms", "tts_first_ms", "filler_used"]
    print("\n" + " | ".join(f"{c:>18}" for c in cols))
    for t in turns:
        print(" | ".join(f"{str(t.get(c)):>18}" for c in cols))
    if turns:
        fa = sorted(t["first_audio_ms"] for t in turns if t.get("first_audio_ms") is not None)
        print(f"\nfirst_audio_ms p50 = {fa[len(fa) // 2]:.0f} ms over {len(fa)} turns (caller stops speaking -> first agent audio sent)")
    (out / "turns.json").write_text(json.dumps(turns, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if len(turns) == len(utterances) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8080/telephony/ws")
    ap.add_argument("--wav", action="append", default=[])
    ap.add_argument("--out", default=str(ROOT / "data" / "smoke"))
    ap.add_argument("--turn-timeout", type=float, default=45)
    sys.exit(asyncio.run(run(ap.parse_args())))


if __name__ == "__main__":
    main()
