"""G.711 mu-law codec and PCM16 helpers (table-driven, vectorised)."""

from __future__ import annotations

import numpy as np

_BIAS = 0x84
_CLIP = 32635


def _build_decode_table() -> np.ndarray:
    u = (~np.arange(256, dtype=np.int32)) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    sample = (((mantissa << 3) + _BIAS) << exponent) - _BIAS
    return np.where(sign != 0, -sample, sample).astype(np.int16)


def _build_encode_table() -> np.ndarray:
    s = np.arange(-32768, 32768, dtype=np.int32)
    sign = np.where(s < 0, 0x80, 0)
    mag = np.minimum(np.abs(s), _CLIP) + _BIAS
    # exponent = index of highest set bit of (mag >> 7), in 0..7
    shifted = mag >> 7
    exponent = np.floor(np.log2(np.maximum(shifted, 1))).astype(np.int32)
    exponent = np.clip(exponent, 0, 7)
    mantissa = (mag >> (exponent + 3)) & 0x0F
    return ((~(sign | (exponent << 4) | mantissa)) & 0xFF).astype(np.uint8)


_DECODE = _build_decode_table()
_ENCODE = _build_encode_table()


def pcm16_from_bytes(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2")


def pcm16_to_bytes(samples: np.ndarray) -> bytes:
    return np.asarray(samples, dtype="<i2").tobytes()


def mulaw_decode(data: bytes) -> bytes:
    """mu-law bytes -> PCM16LE bytes (same sample rate)."""
    idx = np.frombuffer(data, dtype=np.uint8)
    return _DECODE[idx].astype("<i2").tobytes()


def mulaw_encode(pcm: bytes) -> bytes:
    """PCM16LE bytes -> mu-law bytes (same sample rate)."""
    s = pcm16_from_bytes(pcm).astype(np.int32) + 32768
    return _ENCODE[s].tobytes()
