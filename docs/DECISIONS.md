# Architecture Decision Log

Format: `D-NNN | date | status` then context, decision, consequences. Newest last.

---

## D-001 | 2026-11-17 | accepted: Own asyncio frame pipeline instead of Pipecat/LiveKit Agents as the core

**Context.** The spec asks for LiveKit Agents or Pipecat. Our turn manager needs
speculative generation with rollback, backchannel-aware barge-in, an echo gate driven by the
exact playback reference, and per-stage cancellation tokens. Both frameworks have their own
interruption and turn semantics. Overriding them costs more than owning ~1.5k lines of
pipeline, and it would couple every test to a framework's internals.

**Decision.** The voice core is a small, typed, asyncio pipeline that we own (`apps/voice-core`).
LiveKit is used as a **transport** (SIP trunk ingress through LiveKit SIP, plus WebRTC) via an
adapter, the same as Twilio. Pipecat services may be wrapped as ASR/TTS adapters if useful.

**Consequences.** Full control and deterministic tests. We maintain our own pacing, jitter
and flush logic. SIP ingress needs a LiveKit server (or the generic WS adapter behind an SBC).

## D-002 | 2026-11-17 | accepted: Python 3.11 locally, 3.12 in containers

**Context.** The dev box has Python 3.9/3.11/3.13 and no 3.12. NeMo/torch wheels lag on 3.13.

**Decision.** The code targets `>=3.11`. No 3.12-only syntax (e.g. PEP 695 generics).
Containers run 3.12. CI tests 3.11 and 3.12.

## D-003 | 2026-11-17 | accepted: Internal audio format = PCM16 mono 16 kHz, 20 ms frames

**Context.** Telephony is 8 kHz μ-law (Twilio, Exotel) or 8/16 kHz L16. ASR models want
16 kHz. TTS outputs 22.05 or 24 kHz.

**Decision.** Adapters convert at the edge. Inside the system everything is PCM16LE mono
16 kHz in 20 ms frames (320 samples). The resampler is polyphase via numpy (no scipy
dependency in the hot path). TTS output is resampled once on the way out.

**Consequences.** One format to test. Each 8 kHz leg pays a 2× resample on each side (cheap).

## D-004 | 2026-11-17 | accepted: Outbound pacing owned by the gateway, not the provider

**Context.** Twilio buffers whatever we send, so a "clear" is the only way to stop audio we
have already sent. Sending all TTS audio at once makes barge-in depend on the provider's clear
latency and loses track of what the caller actually heard (needed for AEC reference and for
truncating the transcript at the interruption point).

**Decision.** `PlaybackBuffer` releases audio in real time, keeping a small lead (default
100 ms) ahead of the wire. Flush = drop the local buffer + send the provider clear. Marks
track what was played.

**Consequences.** At most about 100 ms of audio is in flight at barge-in, so the cut is bounded
locally. We also know exactly which words the caller heard.

## D-005 | 2026-11-17 | accepted: Benchmark hardware is a 4 GB laptop GPU; the 16 GB target is extrapolated

**Context.** The dev box is an RTX 3050 Laptop (4 GB VRAM) on Windows 11. The target is a
Linux box with a ~16 GB GPU and all three models co-resident.

**Decision.** Milestone (a2) benchmarks run here and are labelled with this hardware.
Models that do not fit in 4 GB at once are benchmarked one at a time. Co-residency and
calls-per-GPU for the 16 GB target are marked *extrapolated* in the sizing table until
`bench/` is run on target hardware. The scripts are written to be run there unchanged.

## D-006 | 2026-11-17 | accepted: SIP/WebRTC ingress through a bridge onto the generic WS protocol

**Decision.** The core speaks one internal media protocol (generic WS). SIP trunks reach it
through LiveKit SIP (a bridge worker that joins the room and forwards PCM), or through
FreeSWITCH/an SBC with websocket audio fork. This keeps SIP/RTP/SRTP/jitter handling in
mature software instead of Python.

## D-007 | 2026-11-17 | accepted: Keep 20% of CPU, RAM and VRAM free; hardware profiles

**Context.** The operator requires 15-20% of the machine to stay free. The reference
machine is a laptop (i5-12450H 8C/12T, 16 GB RAM, of which other apps typically use ~10 GB;
RTX 3050 4 GB) that is also used for other work.

**Decision.** Reserve 20% of each by default (configurable via `VC_RESERVE_*`; 0.15 is the
minimum we recommend). Enforcement, from hard to soft:
1. CPU affinity pins the process to floor(12 × 0.8) = 9 logical CPUs. On this hybrid CPU,
   indices 0-7 are the P-core threads and 8-11 the E-cores, so the OS keeps three E-cores.
   Native thread pools (OpenMP/MKL/OpenBLAS/torch/ONNX/CTranslate2) are capped at 4 each
   before those libraries load.
2. VRAM: `torch.cuda.set_per_process_memory_fraction(0.8)` in model loaders, and a startup
   model-plan check (sum of model sizes + CUDA contexts ≤ 3276 MB) that refuses to load
   models that do not fit.
3. Admission control: new calls are refused (polite TwiML message, WS 1013, `/readyz` 503)
   while smoothed system CPU > 80%, system available RAM < 20% of total, or GPU memory
   > 80%. It measures the **whole machine**, so another app spiking also pauses intake.
   Calls already in progress are never dropped.
4. Docker: `cpus`/`mem_limit` on every service, plus a `.wslconfig` template for Docker Desktop.

Profiles (`config/profiles/`) are auto-selected by detected hardware: `gpu-4gb` (this
laptop), `gpu-16gb` (production target), `cpu`.

**Consequences.** On the 4 GB GPU, Chatterbox cannot co-reside with a 2B LLM inside 3.2 GB,
so the `gpu-4gb` profile runs Kokoro TTS on CPU. Chatterbox stays the default on `gpu-16gb`.
Concurrency on this laptop is capped at 3 calls (an estimate until benchmarked). RAM is the
binding constraint here: with ~5.5 GB free, the model plan (~2.1 GB) fits with only ~0.2 GB
of margin above the reserve. Closing other apps raises capacity.

**What this does not guarantee.** Affinity bounds the CPUs we can run on, not instantaneous
load on those CPUs. RAM limits are enforced by admission checks, not by the OS (on Windows
there is no hard per-process cap without Job Objects; on Linux/Docker the cgroup limit is
hard).

## D-008 | 2026-11-17 | accepted: LLM = Qwen3.5-2B (Q4_K_M) on llama.cpp; Gemma 4 E2B is the alternative

**Context.** The spec names "Gemma 4 2B" and "Qwen 3.5 2B". Verified on Hugging Face: Gemma 4 has no
2B, and the closest is **E2B** (2B effective, ~5B total, 2.96 GB at Q4_K_M). **Qwen3.5-2B** exists
(1.88B, 1.22 GB at Q4_K_M). Both are Apache-2.0. A/B on the reference laptop (docs/BENCHMARKS.md):
equal accuracy (100% intent/slots, EN/HI/Hinglish). Qwen has 2x the decode speed (91 vs 46 tok/s),
a faster first clause (261 vs 353 ms), less GPU memory (1.35 vs 1.54 GB plus Gemma's host-side
embeddings), no 84 s cold start, and resisted 4/4 injections vs 3/4.

**Decision.** Default `qwen3.5-2b` Q4_K_M served by llama.cpp `llama-server` (b12477), pinned to the
NVIDIA device, with grammar-constrained JSON for every structured output. `gemma4-e2b` stays a
configured alternative in `config/models.yaml`. On the 16 GB target, vLLM/SGLang with AWQ/FP8 is the
planned batching path, to be benchmarked there.

**Consequences.** The Vulkan build is used on this laptop: 37 MB, no CUDA runtime download, and GitHub
downloads are slow here. The CUDA build is optional. Qwen3.5's hybrid architecture disables
KV-shift `--cache-reuse`; the shared system-prompt prefix is still reused (LCP).

## D-009 | 2026-11-17 | accepted: ASR = NVIDIA Nemotron-3.5-ASR-Streaming-0.6B (160 ms, int8) via sherpa-onnx

**Context.** Parakeet streaming exports are English-only. Nemotron 3.5 ASR streaming (June 2026,
OpenMDW-1.1, commercial use allowed) is a cache-aware streaming 0.6B model with 40 locales incl.
hi-IN, auto language ID and punctuation. The sherpa-onnx int8 export runs without NeMo/torch, which
avoids a 2+ GB torch install on a 16 GB machine with ~4 GB free.

**Decision.** Default `nemotron35-160ms` int8. Measured: 0% EN WER and ~1% HI CER (synthetic clean +
phone-line audio), 200 ms finalization, and a 400 ms pre-roll required (without it the first word
is dropped). faster-whisper remains the planned fallback adapter (not yet benchmarked).

**Consequences.** On CPU one stream costs ~1.5 cores (RTF 0.76 on 2 threads), which caps this laptop at
~2-3 calls. Next: the onnxruntime CUDA provider for sherpa-onnx (needs CUDA 12 + cuDNN 9 DLLs), and
real accented phone audio in the test set.

## D-010 | 2026-11-17 | accepted: TTS = Kokoro-82M int8 (CPU) on gpu-4gb; Chatterbox Turbo stays default on gpu-16gb

**Context.** Chatterbox Turbo (MIT, 350M, English-only) via its official ONNX q4 export on CPU took
2.5 s for "Sure." and up to 97 s per sentence (RTF 2.5-19), which is unusable. Kokoro int8: 304 ms
for "Sure.", 486 ms for a 6-word clause, RTF 0.40, 391 MB, and it has Hindi voices.

**Decision.** Kokoro int8 + phrase cache + clause chunking on this laptop. Chatterbox remains the spec
default for GPU machines, *unverified* until benchmarked on a GPU. Open experiment: Chatterbox on this
laptop's GPU via onnxruntime-gpu (fits the VRAM budget on paper). When Chatterbox is used, its PerTh
watermark is applied as shipped, and voice cloning only uses consented voices. The benchmark used a
synthetic Kokoro voice as its reference clip for that reason.

## D-011 | 2026-11-17 | accepted: Benchmarks prefer Hugging Face sources; models pinned in bench/models.yaml

**Context.** From the reference network, GitHub release downloads ran at ~0.19 MB/s versus ~2.4 MB/s
from Hugging Face. The sherpa-onnx maintainer mirrors every Nemotron export on HF (`csukuangfj2/...`).
`hf_xet` downloads held ~0.8 GB RSS, so large files use `HF_HUB_DISABLE_XET=1`.

**Decision.** `bench/models.yaml` pins every artifact (repo + file or release URL), HF first. The Kokoro
int8 file comes from a third-party HF mirror (`speaches-ai`) with a size identical to the official
release. Swap in the GitHub URL if provenance matters more than speed.
