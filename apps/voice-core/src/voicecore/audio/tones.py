"""Tone generation (beeps, DTMF feedback, test signals)."""

from __future__ import annotations

import numpy as np

from .frames import INTERNAL_RATE

DTMF_FREQS = {
    "1": (697, 1209), "2": (697, 1336), "3": (697, 1477), "A": (697, 1633),
    "4": (770, 1209), "5": (770, 1336), "6": (770, 1477), "B": (770, 1633),
    "7": (852, 1209), "8": (852, 1336), "9": (852, 1477), "C": (852, 1633),
    "*": (941, 1209), "0": (941, 1336), "#": (941, 1477), "D": (941, 1633),
}  # fmt: skip


def tone(freqs: float | tuple[float, ...], ms: int, rate: int = INTERNAL_RATE, amp: float = 0.25) -> bytes:
    if isinstance(freqs, (int, float)):
        freqs = (float(freqs),)
    n = rate * ms // 1000
    t = np.arange(n) / rate
    sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    ramp = min(n // 2, rate // 200)  # 5 ms fade to avoid clicks
    env = np.ones(n)
    if ramp:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    return (sig * env * amp * 32767).astype("<i2").tobytes()


def silence(ms: int, rate: int = INTERNAL_RATE) -> bytes:
    return b"\x00\x00" * (rate * ms // 1000)


def dtmf_tone(digit: str, ms: int = 120, rate: int = INTERNAL_RATE) -> bytes:
    return tone(DTMF_FREQS[digit], ms, rate)
