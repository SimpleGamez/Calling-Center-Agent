"""Energy VAD with adaptive noise floor, plus a pre-roll ring buffer.

Milestone (b) endpointing is silence-based. Milestone (c) adds Silero VAD, the semantic
end-of-turn model, backchannel classification and barge-in on top of the same events.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import numpy as np

from ..audio import FRAME_MS


@dataclass(slots=True)
class VadEvent:
    kind: str  # "speech_start" | "speech_end"
    t_ms: float  # stream time of the event
    speech_ms: float = 0.0  # duration of the utterance (speech_end only)


class EnergyVAD:
    MAX_NOISE_DB = -35.0
    def __init__(
        self,
        start_frames: int = 3,  # 60 ms of voiced frames to start
        end_silence_ms: int = 550,  # trailing silence that ends the turn
        min_speech_ms: int = 180,  # shorter bursts are noise / clicks
        margin_db: float = 12.0,
        floor_db: float = -48.0,
        preroll_ms: int = 400,
        calibration_ms: int = 200,  # measure the line's noise floor before allowing speech
    ) -> None:
        self.start_frames = start_frames
        self.end_frames = max(1, end_silence_ms // FRAME_MS)
        self.min_speech_frames = max(1, min_speech_ms // FRAME_MS)
        self.margin_db = margin_db
        self.floor_db = floor_db
        self.noise_db: float | None = None
        self.calib_frames = max(1, calibration_ms // FRAME_MS)
        self._seen = 0
        self.in_speech = False
        self._voiced_run = 0
        self._silent_run = 0
        self._speech_frames = 0
        self.t_ms = 0.0
        self.last_voiced_ms = 0.0
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=max(1, preroll_ms // FRAME_MS))

    @staticmethod
    def level_db(pcm: bytes) -> float:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if x.size == 0:
            return -96.0
        rms = math.sqrt(float(np.mean(x * x))) / 32768.0
        return 20 * math.log10(max(rms, 1e-5))

    @property
    def threshold_db(self) -> float:
        return max((self.noise_db if self.noise_db is not None else -60.0) + self.margin_db, self.floor_db)

    @property
    def calibrated(self) -> bool:
        return self._seen >= self.calib_frames

    def _calibrate(self, db: float) -> None:
        # minimum, not mean: the quietest frames are the line's noise floor even if speech or
        # agent echo is present in some of them
        self._seen += 1
        # anything louder than MAX_NOISE_DB is speech, not line noise (e.g. caller talks at once)
        db = min(db, self.MAX_NOISE_DB)
        self.noise_db = db if self.noise_db is None else min(self.noise_db, db)

    def observe(self, frame: bytes) -> None:
        """Noise-floor calibration from audio heard while not listening (e.g. during the greeting)."""
        if not self.calibrated:
            self._calibrate(self.level_db(frame))

    def reset(self) -> None:
        """Back to listening after the agent spoke; keeps the learned noise floor."""
        self.in_speech = False
        self._voiced_run = self._silent_run = self._speech_frames = 0
        self.preroll.clear()

    def process(self, frame: bytes) -> VadEvent | None:
        """Feed one 20 ms frame. Returns an event on state change."""
        self.t_ms += FRAME_MS
        db = self.level_db(frame)
        if self._seen < self.calib_frames:
            self._calibrate(db)
            self.preroll.append(frame)
            return None
        voiced = db > self.threshold_db
        if not self.in_speech:
            # adapt noise floor only outside speech (slow rise, fast fall), capped
            self.noise_db = min(self.MAX_NOISE_DB, self.noise_db + (0.05 if db > self.noise_db else 0.3) * (db - self.noise_db))
            self.preroll.append(frame)
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= self.start_frames:
                self.in_speech = True
                self._silent_run = 0
                self._speech_frames = self._voiced_run
                self.last_voiced_ms = self.t_ms
                return VadEvent("speech_start", self.t_ms - self._voiced_run * FRAME_MS)
            return None
        self._speech_frames += 1
        if voiced:
            self._silent_run = 0
            self.last_voiced_ms = self.t_ms
            return None
        self._silent_run += 1
        if self._silent_run >= self.end_frames:
            self.in_speech = False
            self._voiced_run = 0
            dur = (self._speech_frames - self._silent_run) * FRAME_MS
            self.preroll.clear()
            if self._speech_frames - self._silent_run < self.min_speech_frames:
                return VadEvent("speech_end", self.t_ms, speech_ms=-dur)  # negative = discard (noise)
            return VadEvent("speech_end", self.t_ms, speech_ms=dur)
        return None

    def take_preroll(self) -> bytes:
        data = b"".join(self.preroll)
        self.preroll.clear()
        return data
