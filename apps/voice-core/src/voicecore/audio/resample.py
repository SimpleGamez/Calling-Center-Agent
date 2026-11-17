"""Streaming rational-ratio polyphase resampler (numpy only).

Design: upsample by L, low-pass FIR (Kaiser-windowed sinc), decimate by M, done in a
polyphase form so we only compute the output samples. State (input history and the
fractional output position) carries across calls, so chunked processing matches one-shot
processing apart from the fixed group delay.
"""

from __future__ import annotations

from math import gcd

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Resampler:
    def __init__(self, in_rate: int, out_rate: int, half_taps: int = 16, beta: float = 8.0) -> None:
        if in_rate <= 0 or out_rate <= 0:
            raise ValueError("rates must be positive")
        self.in_rate = in_rate
        self.out_rate = out_rate
        g = gcd(in_rate, out_rate)
        self.L = out_rate // g
        self.M = in_rate // g
        self.passthrough = self.L == self.M
        if self.passthrough:
            return
        L, M = self.L, self.M
        n_taps = 2 * half_taps * max(L, M) + 1
        cutoff = 0.5 / max(L, M) * 0.92  # cycles/sample at the upsampled rate
        n = np.arange(n_taps) - (n_taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(n_taps, beta)
        h = h / h.sum() * L  # unity DC gain after zero-stuffing
        K = -(-n_taps // L)  # ceil
        h = np.concatenate([h, np.zeros(K * L - n_taps)])
        self.K = K
        # h_poly[p, k] = h[p + k*L]
        self._h_poly = h.reshape(K, L).T.copy()
        self._history = np.zeros(K - 1, dtype=np.float64)
        self._u = (K - 1) * L  # next output position, in upsampled units, buffer coords

    @property
    def delay_samples_out(self) -> float:
        """Approximate group delay in output samples."""
        if self.passthrough:
            return 0.0
        return ((self.K * self.L - 1) / 2) / self.M

    def process(self, pcm: np.ndarray) -> np.ndarray:
        """int16 (or float) samples in -> int16 samples out."""
        if self.passthrough:
            return np.asarray(pcm, dtype=np.int16)
        x = np.asarray(pcm, dtype=np.float64)
        buf = np.concatenate([self._history, x])
        B = len(buf)
        L, M, K = self.L, self.M, self.K
        last = B * L - 1
        if self._u > last:
            count = 0
        else:
            count = (last - self._u) // M + 1
        if count > 0:
            u = self._u + np.arange(count) * M
            j0 = u // L
            p = u % L
            windows = sliding_window_view(buf, K)[j0 - K + 1][:, ::-1]
            y = np.einsum("ij,ij->i", windows, self._h_poly[p])
        else:
            y = np.zeros(0)
        next_u = self._u + count * M
        keep = K - 1
        shift = B - keep
        self._history = buf[-keep:] if keep > 0 else np.zeros(0)
        self._u = next_u - shift * L
        return np.clip(np.rint(y), -32768, 32767).astype(np.int16)

    def process_bytes(self, pcm: bytes) -> bytes:
        if self.passthrough:
            return pcm
        return self.process(np.frombuffer(pcm, dtype="<i2")).astype("<i2").tobytes()

    def reset(self) -> None:
        if self.passthrough:
            return
        self._history[:] = 0
        self._u = (self.K - 1) * self.L
