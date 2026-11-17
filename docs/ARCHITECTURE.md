# Architecture

This document covers what exists. Components that are planned but not built are marked *(planned)*.

## Call data path

```
 PSTN/SIP ──► Provider (Twilio | Exotel | Plivo | SIP bridge | simulator)
                 │  websocket (provider wire protocol)
                 ▼
          Transport adapter           apps/voice-core/src/voicecore/transport/
          - parses provider JSON/binary → typed events
          - μ-law/L16 decode, resample wire rate → 16 kHz PCM16
                 │ CallStarted / AudioIn / DtmfIn / MarkPlayed / CallStopped
                 ▼
          run_call() session          gateway/session.py
          - stream-token auth, max duration, inbound idle timeout, registry
                 │
                 ▼
          CallHandler (pipeline)      pipelines/   (echo now; agent pipeline planned)
                 │ enqueue(pcm) / mark() / flush() / hangup()
                 ▼
          PlaybackBuffer              gateway/playback.py
          - 20 ms frames released in real time with a 100 ms lead
          - flush(): drop local queue + provider clear; reports dropped/in-flight ms
          - marks fire locally at play time → exact "what the caller heard"
                 │
                 ▼
          Transport adapter → resample 16 kHz → wire rate, encode, send
```

### Why the gateway paces audio (D-004)

Providers buffer whatever we send. If TTS output were sent as fast as it is produced, a
barge-in could only be stopped by the provider's `clear`, and we would not know how much of
the sentence the caller heard. Real-time pacing bounds unplayed audio at the provider to
`lead_ms`. It also gives the echo canceller an exact reference timeline (planned, milestone c).

## Transports

| Adapter | Endpoint | Wire audio | Status |
|---------|----------|-----------|--------|
| Twilio Media Streams | `POST /telephony/twilio/voice` (TwiML), `WS /telephony/twilio/stream` | μ-law 8 kHz | Implemented to Twilio's documented protocol; tested with a protocol-faithful fake client |
| Generic WS | `WS /telephony/ws` | PCM16 at any negotiated rate | Implemented; tested over a real socket |
| Exotel Voicebot | `WS /telephony/exotel/stream` | L16 8 kHz (configurable) | Stub from published docs, **not verified live** |
| Plivo Audio Streams | `POST /telephony/plivo/answer`, `WS /telephony/plivo/stream` | μ-law 8 kHz | Stub from published docs, **not verified live** |
| SIP / WebRTC | via generic WS from a bridge (LiveKit SIP, FreeSWITCH `mod_audio_stream`, SBC fork) | PCM16 | *(planned)*: LiveKit bridge worker in milestone (i) |

Adding a provider means subclassing `JsonWsTransport` (for JSON+base64 protocols) or
`Transport` and mounting a websocket route. Nothing downstream changes.

## Internal audio contract (D-003)

PCM16LE mono, 16 kHz, 20 ms frames (640 bytes). Conversion happens only in adapters (wire side)
and in TTS adapters (model output side). The resampler is a streaming polyphase FIR. Chunked
output matches one-shot output to within one LSB (tested).
