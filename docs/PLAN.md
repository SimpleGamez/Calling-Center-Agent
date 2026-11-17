# Build Plan: Autonomous Full-Duplex Voice Call Center Agent

Status legend: [ ] todo, [~] in progress, [x] done (verified by tests), [!] done with documented gap

## Guiding principles

1. **Deterministic control, probabilistic language.** A YAML flow engine owns control flow,
   policy, verification and tool calls. The ~2B LLM classifies, extracts slots and phrases text.
   It is never trusted with facts or permissions.
2. **Everything streams; everything is cancellable.** Every pipeline stage is an asyncio task
   that consumes and produces typed frames and honours a per-turn cancellation token.
   Barge-in is a cancel plus a flush, never a special case.
3. **Tenant = data.** No company-specific string lives in `apps/`. CI greps for that.
4. **Test without hardware.** Every model, provider and telephony leg has a deterministic fake
   behind the same interface, so the whole system runs in CI with no GPU, network or accounts.
   Real models are integration-tested where the hardware exists, and the benchmarks say which.
5. **Honest numbers.** Latency and concurrency figures come only from `evals/` and `bench/`
   runs, with the hardware named. Targets not met are listed with a mitigation.

## Milestones

| # | Milestone | Exit criteria (all automated) |
|---|-----------|-------------------------------|
| a [x] | Echo bot over telephony, streaming audio | Twilio Media Streams + generic WS adapters; paced 20 ms outbound; flush/clear; DTMF events; tests drive a fake Twilio client end to end |
| a2 [x] | Model benchmarks | `bench/` scripts for ASR (Parakeet/Nemotron vs faster-whisper), LLM (Gemma vs Qwen ~2B), TTS (Chatterbox vs Kokoro/Piper); results + locked choices in DECISIONS.md |
| b [x] | ASR → LLM → TTS loop | Streaming interfaces + local adapters + fakes; per-stage latency metrics (ASR final, LLM TTFT, TTS TTFB, first byte out) |
| c | Full duplex | VAD, AEC/self-speech gate, backchannel classifier, semantic EOT, speculative generation with rollback, barge-in < 200 ms (audio-level test) |
| d | Tools + RAG + identity | Typed tool layer (schemas, timeouts, retries, idempotency, audit), mock CRM, flow engine, constrained decoding, hybrid retrieval, tenants, onboarding CLI |
| e | Autonomy fallbacks | Loop/confusion detection → structured recovery; safety protocol; outage mode; circuit breakers; provider failover; verified dispositions |
| f | Outbound campaigns | Queue, concurrency, retry/backoff, calling windows per TZ, DND/consent, AMD + voicemail policy |
| g | Simulator + evals | Persona-driven caller simulator over the real audio path; CI-gated eval suite; metrics report |
| h | Observability + dashboard | OTel traces, Prometheus, Grafana JSON, web dashboard (live calls, history, tenants, KB upload, config) |
| i | Hardening + load test | Rate limits, spend/duration caps, PII redaction, retention, load test at 50+ calls, sizing table |

## Component map

```
Telephony adapter (Twilio | SIP/WebRTC via LiveKit | generic WS | Exotel | Plivo)
   │  inbound frames (PCM16 @ 16 kHz internal), DTMF, marks
   ▼
MediaGateway (per call) ── outbound PlaybackBuffer (paced, flushable, mark-tracked)
   │
   ├─ AEC / self-speech gate (reference = what we just played)
   ├─ VAD (Silero ONNX; energy fallback)
   ▼
Streaming ASR (Parakeet/Nemotron via NeMo | faster-whisper | cloud | fake)
   ▼ partials / finals with stability
TurnManager (EOT model + heuristics, backchannel classifier, barge-in arbiter, speculation)
   ▼ TurnCommitted / TurnRevoked
DialogueOrchestrator (FlowEngine YAML + LLM NLU/NLG + ToolLayer + Retriever + Memory)
   ▼ text deltas (clause-chunked)
Streaming TTS (Chatterbox | Kokoro | Piper | cloud | fake) + phrase cache + lexicon
   ▼
MediaGateway → telephony
```

## Top risks and mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Dev box is an RTX 3050 **4 GB** laptop on Windows, not the 16 GB Linux target | Cannot benchmark the full co-resident stack or 50-call concurrency here | Benchmarks record hardware; sizing table separates measured from extrapolated; CPU/low-VRAM config is the measured baseline; scripts are ready to run on the target box |
| Chatterbox is not a native streaming TTS; first-chunk latency may exceed budget | p50 < 800 ms at risk | Clause chunking, short first-chunk fast path, phrase cache, pre-warm; Kokoro fallback under load; measure and document |
| 2B LLMs give unreliable tool calls and grounding | Wrong actions, hallucination | Flow engine owns actions; JSON-schema constrained decoding; validate → retry once → scripted; retrieval-templated answers; groundedness gate |
| Hinglish / Indian-accent ASR WER | Misheard entities | Read-back confirmation of critical entities; lexicon biasing; ASR A/B on accented test audio |
| Echo on PSTN legs (no AEC on the far side) | Self-interruption | Reference-based echo gate + playback-aware VAD thresholds; tested with synthetic echo |
| Model and package churn (exact model IDs) | Build breakage | Model IDs live in `config/models.yaml`, verified at build time; adapters fail loudly at startup, never mid-call |
| Docker daemon unavailable on dev box | Can't verify compose here | Compose files linted; full stack also runnable with `make dev` (in-process fakes) |

## Out of scope (explicit)

- Human handoff of any kind (by design).
- Legal sign-off on compliance; we ship hooks and a checklist (see SECURITY.md).

## Progress log

- **2026-11-17: (a) done.** 33 tests pass: codec, resampler, pacing/flush/marks, all four
  provider protocols, and e2e echo over Twilio and generic WS through the real FastAPI app.
  Live smoke run over a real socket: 2.0 s sent, 2.22 s received (beep + gap + echo).
  Not verified: Exotel/Plivo against live accounts; `docker compose up` (Docker daemon not
  running on the dev box; `docker compose config` validates, image build runs in CI).
  SIP/WebRTC ingress moved to (i) as a LiveKit bridge over the generic WS protocol.
- **2026-11-17: resource headroom (D-007).** Hardware profiles plus a 20% reserve on
  CPU/RAM/VRAM: CPU affinity, thread caps, VRAM fraction, model-plan check, live admission
  control, Docker caps. 50 tests pass. Live check on the reference laptop: pinned to CPUs 0-8,
  85 MB RSS and about 0% CPU during an echo call; the gpu-4gb plan fits (2950/3276 MB VRAM).
  The (a2) benchmarks for this machine will use the gpu-4gb profile and measure the real model sizes.
- **2026-11-17: (a2) done (laptop scope).** Models verified on HF and benchmarked one at a time
  under the headroom guard. Locked: Qwen3.5-2B (LLM), Nemotron-3.5 streaming 160 ms (ASR, incl.
  Hindi), Kokoro int8 (TTS on this laptop). Chatterbox is too slow on CPU (GPU experiment open). The
  latency budget is not met yet: est. 2.8 s today, 0.7-1.2 s with the mitigations planned for (b)/(c).
  See docs/BENCHMARKS.md. Not done: faster-whisper fallback benchmark, 16 GB target runs, real
  accented audio, CUDA builds.
- **2026-11-17: (b) done.** 74 tests pass. Conversational agent pipeline (`pipeline=agent`) with
  EnergyVAD, streaming ASR (sherpa-onnx Nemotron), streaming LLM (llama-server Qwen3.5), and
  streaming TTS (Kokoro int8) with clause chunking, text normalization, and startup phrase cache.
  Deterministic fakes allow full e2e testing over websocket transport with no models loaded.
  Per-stage turn latency metrics exposed via `/metrics/latency` and `/calls/{id}`. `scripts/agent_smoke.py`
  provides live phone-like smoke verification.
