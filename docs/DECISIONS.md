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
