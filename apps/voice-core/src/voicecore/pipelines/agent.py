"""Milestone (b) conversational agent: VAD -> streaming ASR -> LLM (streamed) -> clause TTS -> playback.

Half-duplex in (b): caller audio is ignored while the agent thinks or speaks. Milestone (c) adds
full duplex (barge-in, backchannels, AEC, semantic end-of-turn, speculative generation) on top of
these same stages.

Latency is measured per turn (all ms):
  asr_final_ms        end-of-turn decision -> final transcript
  llm_ttft_ms         LLM request -> first token
  llm_first_clause_ms LLM request -> first speakable clause
  tts_first_ms        first clause ready -> its audio ready (0 when cached)
  reply_ready_ms      caller stopped speaking -> first reply audio queued
  first_audio_ms      caller stopped speaking -> first agent audio frame sent on the wire
  from_eot_ms         end-of-turn decision -> first agent audio frame sent
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import structlog
import yaml

from ..audio import FrameChunker
from ..config import config_dir
from ..gateway import CallContext
from ..speech.chunker import ClauseChunker
from ..speech.host import SpeechHost
from ..speech.interfaces import Transcript
from ..speech.vad import EnergyVAD
from ..transport import AudioIn

log = structlog.get_logger(__name__)


@dataclass
class AgentConfig:
    system_prompt: str
    greeting: str
    greeting_hi: str = ""
    filler: str = "One moment."
    filler_after_ms: int = 1100
    cached_phrases: list[str] = field(default_factory=list)
    no_speech_reprompt: str = "Are you still there?"
    no_speech_timeout_s: float = 12
    no_speech_hangup_after: int = 2
    goodbye: str = "Thanks for calling. Goodbye."
    max_reply_tokens: int = 90
    temperature: float = 0.3
    history_turns: int = 6
    vad: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "AgentConfig":
        p = path or (config_dir() / "agent.yaml")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def phrases(self) -> list[tuple[str, str]]:
        out = [(self.greeting, "en"), (self.filler, "en"), (self.no_speech_reprompt, "en"), (self.goodbye, "en")]
        out += [(p, "en") for p in self.cached_phrases]
        if self.greeting_hi:
            out.append((self.greeting_hi, "hi"))
        seen, uniq = set(), []
        for t, lang in out:
            if (t, lang) not in seen:
                seen.add((t, lang))
                uniq.append((t, lang))
        return uniq


@dataclass
class TurnMetrics:
    turn: int
    user_text: str = ""
    language: str = ""
    speech_ms: float = 0.0
    eot_silence_ms: float = 0.0
    asr_final_ms: float | None = None
    llm_ttft_ms: float | None = None
    llm_first_clause_ms: float | None = None
    tts_first_ms: float | None = None
    reply_ready_ms: float | None = None
    first_audio_ms: float | None = None
    from_eot_ms: float | None = None
    filler_used: bool = False
    clauses: int = 0
    reply_text: str = ""
    llm_total_ms: float | None = None
    error: str = ""
    # internal timestamps (loop time, seconds)
    t_user_end: float = field(default=0.0, repr=False)
    t_eot: float = field(default=0.0, repr=False)

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("t_user_end"), d.pop("t_eot")
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()}


def _now() -> float:
    return asyncio.get_running_loop().time()


class AgentHandler:
    def __init__(self, host: SpeechHost, cfg: AgentConfig, on_turn=None) -> None:  # noqa: ANN001
        self.host = host
        self.cfg = cfg
        self.on_turn = on_turn  # callback(call_id, TurnMetrics) for aggregate stats
        self.state = "starting"  # listening | thinking | speaking
        self.history: list[dict] = []
        self.turns: list[TurnMetrics] = []
        self._q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1500)
        self._frames = FrameChunker()
        self._tasks: list[asyncio.Task] = []
        self._stream = None
        self._awaiting_first: TurnMetrics | None = None
        self._last_partial = ""
        self._last_activity = 0.0
        self._reprompts = 0
        self.dropped_frames = 0
        self.lang = "en"

    # ------------------------------------------------------------------ CallHandler
    async def on_start(self, ctx: CallContext) -> None:
        self.ctx = ctx
        v = self.cfg.vad
        self.vad = EnergyVAD(end_silence_ms=int(v.get("end_silence_ms", 550)), min_speech_ms=int(v.get("min_speech_ms", 180)),
                             preroll_ms=int(v.get("preroll_ms", 400)))
        ctx.playback.on_frame_sent = self._frame_sent
        self.lang = ctx.info.params.get("language", "en")
        greeting = self.cfg.greeting_hi if self.lang == "hi" and self.cfg.greeting_hi else self.cfg.greeting
        self.state = "speaking"
        await self._speak_phrase(greeting, self.lang)
        await self._event("agent_text", text=greeting, turn=0)
        self._tasks.append(asyncio.create_task(self._listen(), name="agent-listen"))
        self._tasks.append(asyncio.create_task(self._watchdog(), name="agent-watchdog"))
        self._tasks.append(asyncio.create_task(self._after_playback("listening"), name="agent-greet-wait"))

    async def on_audio(self, ctx: CallContext, ev: AudioIn) -> None:
        for f in self._frames.push(ev.pcm):
            try:
                self._q.put_nowait(f)
            except asyncio.QueueFull:
                self.dropped_frames += 1

    async def on_dtmf(self, ctx: CallContext, digit: str) -> None:
        await self._event("dtmf", digit=digit)
        if digit == "*":
            await ctx.hangup("caller_requested", drain=False)

    async def on_mark(self, ctx: CallContext, name: str) -> None:
        pass

    async def on_stop(self, ctx: CallContext, reason: str) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        ctx.data["turns"] = [t.public() for t in self.turns]
        log.info("agent.call_summary", call_id=ctx.info.call_id, turns=len(self.turns), dropped_frames=self.dropped_frames,
                 first_audio_ms=[t.first_audio_ms for t in self.turns])

    # ------------------------------------------------------------------ helpers
    async def _event(self, kind: str, **data: Any) -> None:
        send = getattr(self.ctx.transport, "send_event", None)
        if send is not None:
            try:
                await send({"kind": kind, **data})
            except Exception:
                pass

    async def _speak_phrase(self, text: str, lang: str) -> None:
        pcm = self.host.cache.get(text, lang) or await self.host.tts.synthesize(text, lang)
        self.ctx.playback.enqueue(pcm)
        self.ctx.playback.end_segment()

    async def _after_playback(self, next_state: str) -> None:
        await asyncio.sleep(0.05)
        await self.ctx.playback.wait_idle(timeout=60)
        while not self._q.empty():  # discard audio heard while we were talking (half duplex)
            self.vad.observe(self._q.get_nowait())
        self.vad.reset()
        self.state = next_state
        self._last_activity = _now()
        await self._event("state", state=next_state)

    def _frame_sent(self, frame: bytes, play_at: float) -> None:
        m = self._awaiting_first
        if m is not None:
            t = _now()
            m.first_audio_ms = (t - m.t_user_end) * 1000
            m.from_eot_ms = (t - m.t_eot) * 1000
            self._awaiting_first = None

    # ------------------------------------------------------------------ listening
    async def _listen(self) -> None:
        while True:
            frame = await self._q.get()
            if self.state != "listening":
                self.vad.observe(frame)  # calibrate the line's noise floor during the greeting
                continue
            ev = self.vad.process(frame)
            if ev is not None and ev.kind == "speech_start":
                self._stream = self.host.asr.create_stream("auto")
                self._last_partial = ""
                self._last_activity = _now()
                await self._asr_feed(self.vad.take_preroll())
                await self._event("vad", state="speech_start")
                continue
            if self.vad.in_speech and self._stream is not None:
                await self._asr_feed(frame)
            if ev is not None and ev.kind == "speech_end":
                stream, self._stream = self._stream, None
                await self._event("vad", state="speech_end")
                if stream is None or ev.speech_ms < 0:
                    continue  # too short: noise/click
                await self._end_of_turn(stream, ev.speech_ms)

    async def _asr_feed(self, pcm: bytes) -> None:
        if not pcm:
            return
        part = await self._stream.accept(pcm)
        if part is not None and part.text and part.text != self._last_partial:
            self._last_partial = part.text
            await self._event("transcript", text=part.text, final=False)

    async def _end_of_turn(self, stream, speech_ms: float) -> None:  # noqa: ANN001
        t_eot = _now()
        silence = self.vad.end_frames * 20
        m = TurnMetrics(turn=len(self.turns) + 1, speech_ms=speech_ms, eot_silence_ms=silence, t_eot=t_eot, t_user_end=t_eot - silence / 1000)
        self.state = "thinking"
        final: Transcript = await stream.finish()
        m.asr_final_ms = (_now() - t_eot) * 1000
        m.user_text, m.language = final.text, final.language or "en"
        await self._event("transcript", text=final.text, final=True, language=m.language)
        if not final.text.strip():
            self.state = "listening"
            return
        self._reprompts = 0
        self.turns.append(m)
        task = asyncio.create_task(self._respond(m), name=f"agent-turn-{m.turn}")
        self._tasks.append(task)

    # ------------------------------------------------------------------ responding
    def _messages(self, user_text: str) -> list[dict]:
        self.history.append({"role": "user", "content": f"<caller>{user_text}</caller>"})
        keep = self.history[-(2 * self.cfg.history_turns) :]
        return [{"role": "system", "content": self.cfg.system_prompt}, *keep]

    async def _respond(self, m: TurnMetrics) -> None:
        pb = self.ctx.playback
        clauses: asyncio.Queue = asyncio.Queue()
        reply_parts: list[str] = []
        audio_started = asyncio.Event()
        lang = "hi" if m.language == "hi" else "en"
        self._awaiting_first = m

        async def produce() -> None:
            t0 = _now()
            chunker = ClauseChunker()
            agen = self.host.llm.stream_chat(self._messages(m.user_text), self.cfg.max_reply_tokens, self.cfg.temperature)
            try:
                async for delta in agen:
                    if m.llm_ttft_ms is None:
                        m.llm_ttft_ms = (_now() - t0) * 1000
                    reply_parts.append(delta)
                    for c in chunker.push(delta):
                        if m.llm_first_clause_ms is None:
                            m.llm_first_clause_ms = (_now() - t0) * 1000
                        await clauses.put((c, _now()))
                for c in chunker.flush():
                    if m.llm_first_clause_ms is None:
                        m.llm_first_clause_ms = (_now() - t0) * 1000
                    await clauses.put((c, _now()))
            finally:
                await agen.aclose()
                m.llm_total_ms = (_now() - t0) * 1000
                await clauses.put(None)

        async def consume() -> None:
            while (item := await clauses.get()) is not None:
                text, t_ready = item
                clause_lang = "hi" if any("ऀ" <= ch <= "ॿ" for ch in text) else lang
                pcm = self.host.cache.get(text, clause_lang)
                if pcm is None:
                    pcm = await self.host.tts.synthesize(text, clause_lang)
                if m.tts_first_ms is None:
                    m.tts_first_ms = (_now() - t_ready) * 1000
                    m.reply_ready_ms = (_now() - m.t_user_end) * 1000
                    audio_started.set()
                    self.state = "speaking"
                pb.enqueue(pcm)
                pb.end_segment()
                m.clauses += 1

        async def filler() -> None:
            delay = m.t_user_end + self.cfg.filler_after_ms / 1000 - _now()
            if delay > 0:
                try:
                    await asyncio.wait_for(audio_started.wait(), delay)
                    return
                except asyncio.TimeoutError:
                    pass
            if not audio_started.is_set():
                pcm = self.host.cache.get(self.cfg.filler, "en")
                if pcm:
                    m.filler_used = True
                    pb.enqueue(pcm)
                    pb.end_segment()

        filler_task = asyncio.create_task(filler())
        try:
            await asyncio.gather(produce(), consume())
        except Exception as e:  # LLM/TTS failure: apologise instead of dead air (full outage mode in milestone e)
            log.exception("agent.turn_failed", turn=m.turn)
            m.error = f"{type(e).__name__}: {e}"
            await self._speak_phrase("Sorry, I didn't catch that. Could you say it again?", "en")
        finally:
            filler_task.cancel()
        m.reply_text = "".join(reply_parts).strip()
        if m.reply_text:
            self.history.append({"role": "assistant", "content": m.reply_text})
        await self._event("agent_text", text=m.reply_text, turn=m.turn)
        await self._after_playback("listening")
        if self._awaiting_first is m:
            self._awaiting_first = None
        await self._event("turn_metrics", **m.public())
        log.info("agent.turn", call_id=self.ctx.info.call_id, **{k: v for k, v in m.public().items() if k not in ("reply_text", "user_text")})
        if self.on_turn:
            self.on_turn(self.ctx.info.call_id, m)

    # ------------------------------------------------------------------ silence handling
    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            if self.state != "listening" or self.vad.in_speech:
                continue
            if _now() - self._last_activity < self.cfg.no_speech_timeout_s:
                continue
            self._reprompts += 1
            if self._reprompts > self.cfg.no_speech_hangup_after:
                self.state = "speaking"
                await self._speak_phrase(self.cfg.goodbye, "en")
                await self._event("agent_text", text=self.cfg.goodbye, turn=-1)
                await self.ctx.hangup("no_speech", drain=True)
                return
            self.state = "speaking"
            await self._speak_phrase(self.cfg.no_speech_reprompt, "en")
            await self._event("agent_text", text=self.cfg.no_speech_reprompt, turn=-1)
            await self._after_playback("listening")


def latency_summary(turns: list[TurnMetrics]) -> dict:
    def pct(xs: list[float], p: float) -> float | None:
        xs = sorted(x for x in xs if x is not None)
        if not xs:
            return None
        k = (len(xs) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
        return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)

    keys = ("first_audio_ms", "from_eot_ms", "asr_final_ms", "llm_ttft_ms", "llm_first_clause_ms", "tts_first_ms", "reply_ready_ms")
    return {
        "turns": len(turns),
        **{k: {"p50": pct([getattr(t, k) for t in turns], 50), "p95": pct([getattr(t, k) for t in turns], 95)} for k in keys},
        "filler_rate": round(sum(t.filler_used for t in turns) / len(turns), 3) if turns else None,
        "time": time.time(),
    }
