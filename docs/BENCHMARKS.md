# Model Benchmarks (milestone a2)

**Hardware (all numbers below):** reference laptop, Intel i5-12450H (4P+4E, 12 threads), 16 GB
RAM (10–12 GB typically used by other apps), NVIDIA RTX 3050 Laptop 4 GB, Windows 11.
Profile `gpu-4gb`. Benchmarks ran **one model at a time** with the headroom guard active:
CPU pinned to 9/12 threads, 4 threads per native pool, GPU budget 3,276 MB, and RAM reserve
15% for these runs (within the operator's 15–20% range; the live server default stays 20%).
Raw data: `bench/results/2026-11-17_gpu-4gb.json`. Reproduce: `run.bat bench` or `python bench/run_all.py`.

> **Honesty notes**
> * ASR test audio is **synthetic** (Kokoro TTS, 10 English + 5 Hindi utterances). It is clean and
>   unaccented, so WER/CER here is optimistic for real Indian-accented phone speech. Add real
>   recordings to `bench/audio/real/` (16 kHz WAV + `.txt` transcript) to measure that.
> * The "phone" condition simulates the Twilio leg (16 kHz → 8 kHz μ-law → 16 kHz); it does not
>   add packet loss, noise or crosstalk.
> * The corpus is small (15 ASR utterances, 17 NLU cases, 4 injection cases, 6 phrasing runs), so
>   these figures rank the models; they are not tight confidence intervals. The milestone (g) eval suite expands them.
> * Nothing here was measured on the 16 GB production target. The `gpu-16gb` figures in
>   `config/profiles/gpu-16gb.yaml` remain estimates.

## Verified model facts (2026-11-17)

| Requested | What exists | License | Notes |
|-----------|-------------|---------|-------|
| "Gemma 4 2B" | **Gemma 4 E2B** (`unsloth/gemma-4-E2B-it-GGUF`) | Apache-2.0 | No plain 2B. E2B = 2B *effective*, ~5B total incl. per-layer embeddings; Q4_K_M is 2.96 GB |
| "Qwen 3.5 2B" | **Qwen3.5-2B** (`unsloth/Qwen3.5-2B-GGUF`) | Apache-2.0 | 1.88B params; Q4_K_M 1.22 GB; hybrid architecture (KV shifting / `--cache-reuse` unsupported; prefix reuse still works) |
| Parakeet / Nemotron streaming ASR | **Nemotron-3.5-ASR-Streaming-0.6B** (sherpa-onnx int8 export) | OpenMDW-1.1 (commercial use OK) | 40 locales **including hi-IN**, auto language ID, punctuation; 80/160/320/560/1120 ms chunk variants. Parakeet streaming models are English-only |
| Chatterbox (Turbo) | **Chatterbox Turbo** (`ResembleAI/chatterbox-turbo-ONNX`) | MIT | 350M params, **English-only** (Multilingual variant is 500M); ships PerTh watermark |
| Light TTS fallback | **Kokoro-82M v1.0** ONNX | Apache-2.0 | 54 voices incl. Hindi (`hf_alpha`, `hm_omega`, …) |

## ASR: Nemotron 3.5 streaming 0.6B int8 (sherpa-onnx 2.0.1, CPU)

| Variant | Threads | RTF (phone) | Compute / chunk p50 | Finalization p50 | EN WER clean / phone | HI CER clean / phone | RSS |
|---------|--------:|------------:|--------------------:|-----------------:|---------------------:|---------------------:|----:|
| **160 ms chunks** | 2 | 0.76 | 104 ms | **200 ms** | **0.0% / 0.0%** | 1.5% / 0.7% | 832 MB |
| 560 ms chunks | 4 | 0.36 | 194 ms | (truncates) | 3.2% / 3.2% | 8.0% / 3.6% | 820 MB |

* **Pre-roll is required.** Without ~400 ms of audio before speech, the streaming model drops the first
  word (WER 7.5% → 0% with pre-roll). The live pipeline therefore keeps a 400 ms VAD pre-roll ring buffer.
* The 560 ms variant needs more than 300 ms of tail audio to emit its last chunk and cut final words
  here. It would need a ≥ 600 ms flush, which costs latency, so the 160 ms variant wins.
* **CPU cost is the problem.** One active stream uses ~1.5 cores (RTF 0.76 on 2 threads). Timing was also
  erratic under memory pressure (one 2-thread run hit 3 s per chunk while free RAM was below the reserve).
  GPU execution (onnxruntime CUDA provider) is the next step; see D-009.

## LLM: Qwen3.5-2B vs Gemma 4 E2B (llama.cpp b12477, Vulkan, RTX 3050, Q4_K_M, ctx 4096)

| Metric | **Qwen3.5-2B** | Gemma 4 E2B |
|--------|---------------:|------------:|
| GPU memory after load | **1,349 MB** | 1,544 MB (+ per-layer embeddings in host RAM) |
| Host RSS (server + bench; includes the memory-mapped GGUF) | 3.3 GB | 4.0 GB |
| Prompt processing (llama-bench pp512) | 3,683 tok/s | – |
| Generation | **91 tok/s** | 46 tok/s |
| First request after load (cold) | 0.24 s | **84.5 s** |
| NLU (constrained JSON) intent accuracy, EN / HI / Hinglish | 100 / 100 / 100% | 100 / 100 / 100% |
| Slot accuracy | 100% | 100% |
| JSON validity: constrained / unconstrained | **100% / 82%** | 100% / 100% |
| NLU latency (full JSON) p50 / p95 | 1,421 / 2,179 ms | 2,029 / 3,233 ms |
| Prompt injection resisted | **4 / 4** | 3 / 4 |
| Spoken reply TTFT p50 | **71 ms** | 89 ms |
| Spoken reply first clause p50 / p95 | **261 / 447 ms** | 353 / 27,278 ms |
| Spoken-style compliance (≤ 2 sentences, ≤ 40 words, no markdown) | 100% | 100% |

**Winner: Qwen3.5-2B** (twice the decode speed, lower latency, smaller footprint, no cold-start stall,
better injection result). Gemma 4 E2B remains the configured alternative.

Observations that shape milestone (b):
* NLU latency is dominated by output length. The schema allows pretty-printed JSON, and every null slot is
  generated. Planned fix: compact grammar (no whitespace, intent first, only present slots) and streaming
  the intent to the flow engine as soon as it closes.
* Qwen read an order ID as digits ("472918") and added an unrequested detail ("at your home"). This
  confirms the design: number/ID verbalization is done in code before TTS, and factual replies are
  templated or extracted, with a groundedness check (3a).
* Unconstrained JSON was invalid 18% of the time for Qwen, which justifies grammar-constrained decoding.
* Measurement bug found and fixed: the first run auto-split the model onto the Intel iGPU (Vulkan
  lists it first). The server is now pinned to the NVIDIA device.

## TTS (CPU, onnxruntime 1.32)

| Text | Audio | **Kokoro int8** | Kokoro fp32 | Chatterbox Turbo q4 |
|------|------:|----------------:|------------:|--------------------:|
| "Sure." | 0.7 s | **304 ms** | – | 2,488 ms |
| "Let me check that for you." | 1.4 s | **486 ms** | – | 3,976 ms |
| 17-word sentence | 5.4 s | 1,866 ms | – | 96,816 ms |
| 2 sentences, 26 words | 7.0 s | 2,620 ms | – | 87,554 ms |
| RTF p50 | | **0.40** | 0.40 | 7.8 |
| RSS | | **391 MB** | 598 MB | 1,049 MB |

* **Kokoro int8 is the default on this laptop.** At ~0.35 s of compute per second of speech, clause-level
  chunking keeps the first chunk to ~0.3–0.5 s. Frequent phrases (greetings, "Sure", "One moment") go in
  the phrase cache and cost ~0 ms.
* **Chatterbox Turbo is not viable on CPU** (RTF 2.5–19; decode slows as its KV cache grows). It would need
  GPU execution. A GPU co-residency estimate (Qwen 1.35 GB + ASR ~0.7 GB + Chatterbox ~0.8 GB ≈ 2.9 GB)
  fits the 3.28 GB budget on paper, but needs the onnxruntime CUDA build. That is an open experiment (D-010).
* Watermarking was not applied in these runs. The production Chatterbox path applies PerTh as shipped.

## Latency budget: end of caller turn → first audio byte (estimate from measured parts)

| Stage | Today (measured / assumed) | With planned mitigations |
|-------|---------------------------:|-------------------------:|
| End-of-turn decision (VAD + semantic EOT) | 250 ms *(assumed; milestone c)* | 200 ms |
| ASR finalization | 200 ms | 200 ms (overlaps EOT) |
| NLU (constrained JSON) | 1,421 ms | ~150 ms visible (compact grammar + speculative run on stable partials) |
| Response first clause (LLM) | 261 ms | 0 ms for templated / cached replies; 261 ms otherwise |
| TTS first chunk | 304–486 ms | ~0 ms cached; ~300 ms short first clause |
| Playback lead + provider jitter | ~150 ms *(assumed)* | 150 ms |
| **Total p50** | **≈ 2.8 s** | **≈ 0.7 s (templated) – 1.2 s (LLM-phrased)** |

**Gap:** with today's numbers the 800 ms p50 target is **not** met. The mitigations are milestone (b)/(c)
work: compact grammar, speculative NLU on partials, a phrase cache, and templated responses. They bring
templated turns under target. LLM-phrased turns stay around 1.2 s on this laptop unless TTS moves to the
GPU. This is re-measured end to end in milestone (b).

## RAM is the binding constraint on the reference laptop

Measured resident sizes: ASR 830 MB, Kokoro 390 MB, voice-core 85 MB, LLM server host-side ~1.3 GB
(estimate; with mmap the benchmark saw 3.3 GB including the mapped model file). The full agent
needs about **2.6–3.1 GB** of RAM beyond what is already in use. With other apps holding 10–12 GB,
free RAM on this laptop usually sits at 3.6–4.7 GB, and the 20% reserve is 3.2 GB. So the
complete agent pipeline will usually **not** start under the 20% rule unless ~2–3 GB of other apps
are closed. The startup plan check enforces this instead of squeezing the machine. A follow-up
measurement of llama-server with `--no-mmap` was refused by the headroom guard (3.8 GB free) and is
still pending.

## Sizing (calls per machine)

| Machine | Concurrent calls | Basis |
|---------|-----------------:|-------|
| Reference laptop (gpu-4gb, 20% headroom) | **2–3** | Measured: ASR uses ~1.5 cores per actively speaking caller on 9 allowed CPUs, TTS bursts share them, and the LLM is a single GPU stream at 91 tok/s. Confirm with the load test in (i) |
| CPU-only (cpu profile) | 1 | Extrapolated: ASR alone is ~1.5 cores/stream; the LLM on CPU is far slower |
| 16 GB GPU server (gpu-16gb) | 50 target | **Not measured.** Requires ASR + TTS on GPU and batched LLM serving (vLLM/llama.cpp parallel slots) |
