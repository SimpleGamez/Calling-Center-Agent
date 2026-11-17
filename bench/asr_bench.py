"""Streaming ASR benchmark: NVIDIA Nemotron 3.5 ASR streaming 0.6B (int8) via sherpa-onnx, CPU.

For each model / thread count:
  * feeds audio in 20 ms packets exactly like the live call path, decoding whenever a chunk is ready
  * compute per chunk (p50/p95), real-time factor, and finalization latency (compute after the
    caller stops speaking: tail silence + input_finished)
  * accuracy on two channel conditions: clean 16 kHz and simulated phone line
    (16 kHz -> 8 kHz -> mu-law -> 16 kHz, i.e. the real Twilio path)
  * English WER and Hindi CER on bench/audio/synth (+ bench/audio/real if present)

    python bench/asr_bench.py [nemotron35-160ms] [nemotron35-560ms] [--threads 2,4]
"""

from __future__ import annotations

import re
import sys
import unicodedata
import wave
from pathlib import Path

import common  # noqa: F401
from common import BUDGET, MODELS, PeakTracker, Skip, need, now, save, summarize

import numpy as np

from voicecore.audio import Resampler, mulaw_decode, mulaw_encode

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIRS = [ROOT / "bench" / "audio" / "synth", ROOT / "bench" / "audio" / "real"]
DIGITS = "zero one two three four five six seven eight nine".split()


def load_set() -> list[dict]:
    items = []
    for d in AUDIO_DIRS:
        for wav in sorted(d.glob("*.wav")):
            txt = wav.with_suffix(".txt")
            if not txt.exists():
                continue
            with wave.open(str(wav), "rb") as w:
                assert w.getframerate() == 16000 and w.getnchannels() == 1, f"{wav} must be 16 kHz mono"
                pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
            lang = "hi" if any("ऀ" <= ch <= "ॿ" for ch in txt.read_text(encoding="utf-8")) else "en"
            items.append({"name": f"{d.name}/{wav.stem}", "lang": lang, "pcm": pcm, "ref": txt.read_text(encoding="utf-8").strip()})
    return items


def phone_line(pcm16k: np.ndarray) -> np.ndarray:
    down, up = Resampler(16000, 8000), Resampler(8000, 16000)
    x = down.process(pcm16k)
    x = np.frombuffer(mulaw_decode(mulaw_encode(x.astype("<i2").tobytes())), "<i2")
    return up.process(x)


# ------------------------------------------------------------------ scoring
def norm_en(s: str) -> list[str]:
    s = s.lower().replace("'", "")
    s = re.sub(r"\d", lambda m: f" {DIGITS[int(m.group())]} ", s)  # 472 -> four seven two
    s = re.sub(r"[^a-z ]+", " ", s)
    return s.split()


def norm_hi(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[।॥.,!?\"'\-:;]", "", s)
    s = re.sub(r"<\|.*?\|>|\[.*?\]", "", s)  # language tags appended in auto mode
    return re.sub(r"\s+", "", s)


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(lang: str, ref: str, hyp: str) -> tuple[int, int]:
    if lang == "hi":
        r, h = norm_hi(ref), norm_hi(hyp)
    else:
        r, h = norm_en(ref), norm_en(re.sub(r"<\|.*?\|>|\[.*?\]", "", hyp))
    return edit_distance(r, h), max(1, len(r))


# ------------------------------------------------------------------ recognizer
def load(model: str, threads: int):
    import sherpa_onnx

    d = MODELS / "asr" / model
    if not (d / "tokens.txt").exists():
        raise FileNotFoundError(d)
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / "encoder.int8.onnx"),
        decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"),
        num_threads=threads,
        sample_rate=16000,
    )


PREROLL_MS = 400  # live path keeps a VAD pre-roll; streaming models drop the first word without it


def run_stream(rec, pcm: np.ndarray, lang: str, preroll_ms: int = PREROLL_MS) -> dict:
    """Feed 20 ms packets; decode when ready. Returns transcript + timing."""
    s = rec.create_stream()
    if lang and s.has_option("language"):
        s.set_option("language", lang)
    x = np.concatenate([np.zeros(16 * preroll_ms, np.float32), pcm.astype(np.float32) / 32768])
    step = 320
    chunk_times, total = [], 0.0
    for i in range(0, len(x), step):
        s.accept_waveform(16000, x[i : i + step])
        while rec.is_ready(s):
            t = now()
            rec.decode_stream(s)
            dt = now() - t
            chunk_times.append(dt * 1000)
            total += dt
    # caller stops: 300 ms of silence then end of input (what the turn manager will do)
    t_end = now()
    s.accept_waveform(16000, np.zeros(4800, np.float32))
    s.input_finished()
    while rec.is_ready(s):
        rec.decode_stream(s)
    final_ms = (now() - t_end) * 1000
    total += final_ms / 1000
    return {"text": rec.get_result(s), "chunk_ms": chunk_times, "compute_s": total, "final_ms": final_ms}


def bench(model: str, threads: int, items: list[dict]) -> dict:
    need(f"{model} x{threads}", ram_mb=900)
    with PeakTracker() as pt:
        t0 = now()
        rec = load(model, threads)
        load_s = now() - t0
        run_stream(rec, items[0]["pcm"][:16000], "")  # warm-up
        out = {"clean": [], "phone": []}
        for cond in ("clean", "phone"):
            for it in items:
                pcm = it["pcm"] if cond == "clean" else phone_line(it["pcm"])
                r = run_stream(rec, pcm, it["lang"])
                e, n = score(it["lang"], it["ref"], r["text"])
                out[cond].append({"name": it["name"], "lang": it["lang"], "ref": it["ref"], "hyp": r["text"], "err": e, "n": n,
                                  "audio_s": round(len(pcm) / 16000, 2), "compute_s": round(r["compute_s"], 3),
                                  "final_ms": round(r["final_ms"], 1), "chunk_ms": r["chunk_ms"]})
                print(f"   [{cond} {it['lang']}] {r['compute_s'] / (len(pcm) / 16000):.2f}xRT  {r['text'][:70]!r}", flush=True)
    res = {"model": model, "threads": threads, "load_s": round(load_s, 2), "resources": pt.report()}
    for cond, rows in out.items():
        chunks = [c for r in rows for c in r["chunk_ms"]]
        audio = sum(r["audio_s"] for r in rows)
        comp = sum(r["compute_s"] for r in rows)
        acc = {}
        for lang, metric in (("en", "wer"), ("hi", "cer")):
            lr = [r for r in rows if r["lang"] == lang]
            if lr:
                acc[f"{lang}_{metric}"] = round(sum(r["err"] for r in lr) / sum(r["n"] for r in lr), 3)
        res[cond] = {
            "rtf": round(comp / audio, 3),
            "chunk_compute_ms": summarize(chunks),
            "final_latency_ms": summarize([r["final_ms"] for r in rows]),
            **acc,
            "samples": [{k: v for k, v in r.items() if k != "chunk_ms"} for r in rows],
        }
    return res


def main(argv: list[str]) -> None:
    threads = [BUDGET.native_threads]
    models = []
    for a in argv:
        if a.startswith("--threads"):
            threads = [int(t) for t in a.split("=", 1)[1].split(",")]
        else:
            models.append(a)
    models = models or ["nemotron35-160ms", "nemotron35-560ms"]
    items = load_set()
    if not items:
        print("No test audio. Run bench/tts_bench.py first (it synthesizes bench/audio/synth).")
        sys.exit(1)
    print(f"{len(items)} utterances ({sum(len(i['pcm']) for i in items) / 16000:.0f} s), threads {threads}")
    results = {}
    for m in models:
        for t in threads:
            key = f"{m}-t{t}"
            print(f"== {key}", flush=True)
            try:
                r = bench(m, t, items)
                results[key] = r
                c, p = r["clean"], r["phone"]
                print(f"   RTF {c['rtf']} | chunk p50 {c['chunk_compute_ms']['p50']} ms | final p50 {c['final_latency_ms']['p50']} ms | "
                      f"EN WER clean {c.get('en_wer')} phone {p.get('en_wer')} | HI CER clean {c.get('hi_cer')} phone {p.get('hi_cer')}", flush=True)
            except Skip as e:
                print(f"   SKIPPED: {e}")
                results[key] = {"skipped": str(e)}
            except FileNotFoundError as e:
                print(f"   MISSING: {e}")
                results[key] = {"skipped": f"missing {e}"}
    print("saved", save("asr", results))


if __name__ == "__main__":
    main(sys.argv[1:])
