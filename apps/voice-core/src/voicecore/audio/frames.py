"""Fixed-size frame chunking for the internal audio format (PCM16LE mono)."""

from __future__ import annotations

INTERNAL_RATE = 16_000
FRAME_MS = 20


def frame_bytes(sample_rate: int = INTERNAL_RATE, frame_ms: int = FRAME_MS) -> int:
    return sample_rate * frame_ms // 1000 * 2


class FrameChunker:
    """Accumulates arbitrary-length PCM16 byte chunks and yields exact frames."""

    def __init__(self, sample_rate: int = INTERNAL_RATE, frame_ms: int = FRAME_MS) -> None:
        self.size = frame_bytes(sample_rate, frame_ms)
        self._buf = bytearray()

    def push(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        n = len(self._buf) // self.size
        out = [bytes(self._buf[i * self.size : (i + 1) * self.size]) for i in range(n)]
        del self._buf[: n * self.size]
        return out

    def flush(self, pad: bool = True) -> bytes | None:
        """Return the residual partial frame (silence-padded if `pad`) and reset."""
        if not self._buf:
            return None
        data = bytes(self._buf)
        self._buf.clear()
        if pad:
            data = data + b"\x00" * (self.size - len(data))
        return data

    def reset(self) -> None:
        self._buf.clear()

    @property
    def pending(self) -> int:
        return len(self._buf)
