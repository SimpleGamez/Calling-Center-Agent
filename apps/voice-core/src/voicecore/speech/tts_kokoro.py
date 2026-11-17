"""Kokoro-82M ONNX TTS (CPU), D-010. Clause-level synthesis, resampled 24 kHz -> 16 kHz."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..audio import Resampler
from .textnorm import normalize_for_speech


class KokoroTTS:
    def __init__(
        self,
        model_dir: Path,
        voice_en: str = "af_heart",
        voice_hi: str = "hf_alpha",
        session_options=None,  # noqa: ANN001 - onnxruntime.SessionOptions
        executor: ThreadPoolExecutor | None = None,
        speed: float = 1.0,
    ) -> None:
        import onnxruntime as ort  # noqa: PLC0415
        from kokoro_onnx import Kokoro  # noqa: PLC0415

        d = Path(model_dir)
        models, voices = sorted(d.glob("*.onnx")), sorted(d.glob("voices*.bin"))
        if not models or not voices:
            raise FileNotFoundError(f"Kokoro files not found in {d} (run: python bench/fetch.py tts.kokoro-int8)")
        sess = ort.InferenceSession(str(models[0]), sess_options=session_options, providers=["CPUExecutionProvider"])
        self.k = Kokoro.from_session(sess, str(voices[0]))
        available = set(self.k.get_voices())
        self.voice_en = voice_en if voice_en in available else sorted(available)[0]
        self.voice_hi = voice_hi if voice_hi in available else self.voice_en
        self.speed = speed
        self.name = f"kokoro:{models[0].name}"
        # single worker: one synthesis at a time keeps TTS from starving ASR threads
        self.executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    def _synth(self, text: str, language: str) -> bytes:
        hindi = language == "hi" or any("ऀ" <= ch <= "ॿ" for ch in text)
        spoken = normalize_for_speech(text)
        if not spoken:
            return b""
        samples, sr = self.k.create(spoken, voice=self.voice_hi if hindi else self.voice_en, lang="hi" if hindi else "en-us", speed=self.speed)
        pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
        return Resampler(sr, 16000).process(pcm).astype("<i2").tobytes()

    async def synthesize(self, text: str, language: str = "en") -> bytes:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self._synth, text, language)
