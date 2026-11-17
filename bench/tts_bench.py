"""TTS benchmark: Kokoro-82M (ONNX int8 / fp32) vs Chatterbox Turbo (ONNX q4), CPU.

Measures per-utterance synthesis latency (= time to first audio for clause-level chunking),
real-time factor, and peak RAM/CPU. Also writes the synthetic reference voice and the ASR test
audio (bench/audio/synth/) that asr_bench.py uses.

    python bench/tts_bench.py [kokoro-int8] [kokoro-fp32] [chatterbox]
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import common  # noqa: F401  (applies CPU/thread limits first)
from common import BUDGET, MODELS, PeakTracker, Skip, need, now, save, summarize

import numpy as np
import onnxruntime as ort
import yaml

from voicecore.audio import Resampler
from voicecore.resources import onnx_session_options

ROOT = Path(__file__).resolve().parents[1]
CORPUS = yaml.safe_load((ROOT / "bench" / "corpus.yaml").read_text(encoding="utf-8"))
AUDIO = ROOT / "bench" / "audio" / "synth"
OUT = ROOT / "bench" / "results" / "audio"


def write_wav(path: Path, x: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(x, dtype=np.float32), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((pcm * 32767).astype("<i2").tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        return x, w.getframerate()


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), sess_options=onnx_session_options(BUDGET), providers=["CPUExecutionProvider"])


# ------------------------------------------------------------------------------------ Kokoro
def load_kokoro(variant: str):
    from kokoro_onnx import Kokoro

    d = MODELS / "tts" / f"kokoro-{variant}"
    models, voices_l = sorted(d.glob("*.onnx")), sorted(d.glob("voices*.bin"))
    if not models or not voices_l:
        raise FileNotFoundError(f"Kokoro files not found in {d}")
    model, voices = models[0], voices_l[0]
    return Kokoro.from_session(session(model), str(voices))


def bench_kokoro(variant: str) -> dict:
    need(f"kokoro-{variant}", ram_mb=600)
    with PeakTracker() as pt:
        t0 = now()
        k = load_kokoro(variant)
        load_s = now() - t0
        voices = k.get_voices()
        k.create("Hello.", voice="af_heart", lang="en-us")  # warm-up
        rows = []
        for i, text in enumerate(CORPUS["tts"]):
            t = now()
            samples, sr = k.create(text, voice="af_heart", lang="en-us")
            dt = now() - t
            dur = len(samples) / sr
            rows.append({"text": text, "latency_ms": round(dt * 1000), "audio_s": round(dur, 2), "rtf": round(dt / dur, 3)})
            write_wav(OUT / f"kokoro-{variant}-en-{i}.wav", samples, sr)
        hi_voice = next((v for v in ("hf_alpha", "hf_beta", "hm_omega") if v in voices), None)
        hi_rows = []
        if hi_voice:
            for i, text in enumerate(CORPUS["asr"]["hi"][:3]):
                t = now()
                samples, sr = k.create(text, voice=hi_voice, lang="hi")
                dt = now() - t
                hi_rows.append({"text": text, "latency_ms": round(dt * 1000), "audio_s": round(len(samples) / sr, 2)})
                write_wav(OUT / f"kokoro-{variant}-hi-{i}.wav", samples, sr)
    short = [r["latency_ms"] for r in rows if r["audio_s"] < 1.5]
    return {
        "model": f"Kokoro-82M v1.0 ONNX {variant}",
        "device": "cpu",
        "threads": BUDGET.native_threads,
        "load_s": round(load_s, 2),
        "voices_total": len(voices),
        "hindi_voice": hi_voice,
        "short_phrase_latency_ms": short,
        "latency_ms": summarize([r["latency_ms"] for r in rows]),
        "rtf": summarize([r["rtf"] for r in rows]),
        "rows": rows,
        "hindi_rows": hi_rows,
        "resources": pt.report(),
    }


def make_test_audio() -> dict:
    """ASR test set + Chatterbox reference voice, synthesized (no real person's voice)."""
    k = load_kokoro("int8")
    voices = set(k.get_voices())
    up = {}
    made = 0
    for lang, voice_list, code in (("en", ["af_heart", "am_michael", "bf_emma", "bm_george"], "en-us"), ("hi", ["hf_alpha", "hm_omega", "hf_beta", "hm_psi"], "hi")):
        vs = [v for v in voice_list if v in voices] or ["af_heart"]
        for i, text in enumerate(CORPUS["asr"][lang]):
            path = AUDIO / f"{lang}-{i:02d}.wav"
            if path.exists():
                continue
            samples, sr = k.create(text, voice=vs[i % len(vs)], lang=code)
            r = up.setdefault(sr, Resampler(sr, 16000))
            r.reset()
            pcm16 = r.process((np.asarray(samples) * 32767).astype(np.int16)).astype(np.float32) / 32768
            write_wav(path, pcm16, 16000)
            (path.with_suffix(".txt")).write_text(text, encoding="utf-8")
            made += 1
    ref = AUDIO / "reference_voice_24k.wav"
    if not ref.exists():
        text = ("Thanks for calling. I can help you check an order, book or change an appointment, "
                "or look into a billing question. What can I do for you today?")
        samples, sr = k.create(text, voice="af_heart", lang="en-us")
        write_wav(ref, samples, sr)
    return {"files_made": made, "reference_voice": str(ref.relative_to(ROOT))}


# ------------------------------------------------------------------------------------ Chatterbox
class ChatterboxTurboOnnx:
    """Port of the official ONNX example (ResembleAI/chatterbox-turbo-ONNX, MIT) using
    onnxruntime + tokenizers only (no torch/transformers). Greedy decoding with repetition penalty."""

    SR = 24000
    START, STOP, SILENCE = 6561, 6562, 4299

    def __init__(self, d: Path, dtype: str = "q4") -> None:
        from tokenizers import Tokenizer

        sfx = "" if dtype == "fp32" else f"_{dtype}"
        self.enc = session(d / "onnx" / f"speech_encoder{sfx}.onnx")
        self.emb = session(d / "onnx" / f"embed_tokens{sfx}.onnx")
        self.lm = session(d / "onnx" / f"language_model{sfx}.onnx")
        self.dec = session(d / "onnx" / f"conditional_decoder{sfx}.onnx")
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.kv_inputs = [(i.name, np.float16 if i.type == "tensor(float16)" else np.float32) for i in self.lm.get_inputs() if "past_key_values" in i.name]
        self.voice = None

    def set_voice(self, wav24k: np.ndarray) -> None:
        cond_emb, prompt_token, spk_emb, spk_feat = self.enc.run(None, {"audio_values": wav24k[np.newaxis, :].astype(np.float32)})
        self.voice = (cond_emb, prompt_token, spk_emb, spk_feat)

    def synth(self, text: str, max_new_tokens: int = 600, penalty: float = 1.2) -> tuple[np.ndarray, int, float]:
        cond_emb, prompt_token, spk_emb, spk_feat = self.voice
        input_ids = np.array([self.tok.encode(text).ids], dtype=np.int64)
        generated = np.array([[self.START]], dtype=np.int64)
        past = None
        t_first_token = None
        t0 = now()
        for i in range(max_new_tokens):
            embeds = self.emb.run(None, {"input_ids": input_ids})[0]
            if i == 0:
                embeds = np.concatenate((cond_emb, embeds), axis=1)
                b, seq, _ = embeds.shape
                past = {name: np.zeros([b, 16, 0, 64], dtype=dt) for name, dt in self.kv_inputs}
                mask = np.ones((b, seq), dtype=np.int64)
                pos = np.arange(seq, dtype=np.int64).reshape(1, -1)
            logits, *present = self.lm.run(None, {"inputs_embeds": embeds, "attention_mask": mask, "position_ids": pos, **past})
            logits = logits[:, -1, :].astype(np.float32)
            sc = np.take_along_axis(logits, generated, axis=1)
            np.put_along_axis(logits, generated, np.where(sc < 0, sc * penalty, sc / penalty), axis=1)
            input_ids = np.argmax(logits, axis=-1, keepdims=True).astype(np.int64)
            if t_first_token is None:
                t_first_token = now() - t0
            generated = np.concatenate((generated, input_ids), axis=-1)
            if input_ids[0, 0] == self.STOP:
                break
            mask = np.concatenate([mask, np.ones((1, 1), dtype=np.int64)], axis=1)
            pos = pos[:, -1:] + 1
            for j, (name, _) in enumerate(self.kv_inputs):
                past[name] = present[j]
        speech = generated[:, 1:-1] if generated[0, -1] == self.STOP else generated[:, 1:]
        n_tokens = speech.shape[1]
        speech = np.concatenate([prompt_token, speech, np.full((1, 3), self.SILENCE, dtype=np.int64)], axis=1)
        wav = self.dec.run(None, {"speech_tokens": speech, "speaker_embeddings": spk_emb, "speaker_features": spk_feat})[0].squeeze(0)
        return wav, n_tokens, t_first_token or 0.0


def bench_chatterbox(dtype: str = "q4") -> dict:
    need("chatterbox-turbo", ram_mb=1500)
    d = MODELS / "tts" / "chatterbox-turbo"
    ref, sr = read_wav(ROOT / "bench" / "audio" / "synth" / "reference_voice_24k.wav")
    assert sr == 24000
    with PeakTracker() as pt:
        t0 = now()
        cb = ChatterboxTurboOnnx(d, dtype)
        load_s = now() - t0
        t = now()
        cb.set_voice(ref)
        voice_s = now() - t
        cb.synth("Hello.", max_new_tokens=60)  # warm-up
        rows = []
        for i, text in enumerate(CORPUS["tts"]):
            t = now()
            wav, n_tok, first_tok_s = cb.synth(text)
            dt = now() - t
            dur = len(wav) / cb.SR
            rows.append({"text": text, "latency_ms": round(dt * 1000), "audio_s": round(dur, 2), "rtf": round(dt / max(dur, 1e-3), 3),
                         "speech_tokens": n_tok, "tokens_per_s": round(n_tok / max(dt, 1e-3), 1)})
            write_wav(OUT / f"chatterbox-{dtype}-en-{i}.wav", wav, cb.SR)
    return {
        "model": f"Chatterbox Turbo ONNX {dtype}",
        "device": "cpu",
        "threads": BUDGET.native_threads,
        "load_s": round(load_s, 2),
        "voice_conditioning_s": round(voice_s, 2),
        "watermark": "not applied in benchmark (PerTh adds post-processing cost; measured in milestone b)",
        "latency_ms": summarize([r["latency_ms"] for r in rows]),
        "rtf": summarize([r["rtf"] for r in rows]),
        "rows": rows,
        "resources": pt.report(),
    }


def main(args: list[str]) -> None:
    which = args or ["kokoro-int8", "kokoro-fp32", "chatterbox"]
    results = {}
    print("making synthetic test audio ...", flush=True)
    results["test_audio"] = make_test_audio()
    for w in which:
        print(f"== {w}", flush=True)
        try:
            if w.startswith("kokoro"):
                results[w] = bench_kokoro(w.split("-", 1)[1])
            elif w == "chatterbox":
                results[w] = bench_chatterbox("q4")
            r = results[w]
            print(f"   latency p50 {r['latency_ms']['p50']} ms, RTF p50 {r['rtf']['p50']}, peak RSS {r['resources']['rss_peak_mb']} MB, "
                  f"min free RAM {r['resources']['system_ram_available_min_mb']} MB", flush=True)
        except Skip as e:
            print(f"   SKIPPED: {e}", flush=True)
            results[w] = {"skipped": str(e)}
        except FileNotFoundError as e:
            print(f"   MISSING MODEL: {e}", flush=True)
            results[w] = {"skipped": f"model files missing: {e}"}
    print("saved", save("tts", results))


if __name__ == "__main__":
    main(sys.argv[1:])
