"""HTTP + websocket entrypoints for every telephony provider."""

from __future__ import annotations

import hmac
from collections.abc import Callable

import structlog
from fastapi import FastAPI, Request, Response, WebSocket, status
from fastapi.responses import JSONResponse

from ..config import Settings, load_settings
from ..gateway import CallRegistry, SessionLimits, run_call, stream_token
from ..gateway.session import HandlerFactory
from ..pipelines import PIPELINES
from ..transport import (
    ExotelTransport,
    GenericWsTransport,
    PlivoTransport,
    StarletteWs,
    Transport,
    TwilioTransport,
)
from ..transport.twilio import connect_stream_twiml, say_hangup_twiml, validate_twilio_signature

log = structlog.get_logger(__name__)


def _secret(s) -> str:  # noqa: ANN001
    return s.get_secret_value() if s is not None else ""


def create_app(settings: Settings | None = None, handler_factory: HandlerFactory | None = None) -> FastAPI:
    settings = settings or load_settings()
    if handler_factory is None:
        if settings.pipeline not in PIPELINES:
            raise ValueError(f"unknown pipeline {settings.pipeline!r}; have {sorted(PIPELINES)}")
        handler_factory = PIPELINES[settings.pipeline]

    app = FastAPI(title="voice-core", version="0.1.0")
    registry = CallRegistry()
    app.state.registry = registry
    app.state.settings = settings
    limits = SessionLimits(
        max_duration_s=settings.max_call_duration_s,
        inbound_idle_timeout_s=settings.inbound_idle_timeout_s,
        lead_ms=settings.playback_lead_ms,
        stream_secret=_secret(settings.stream_secret),
    )

    def _ws_base(request: Request) -> str:
        base = settings.public_base_url or str(request.base_url)
        base = base.rstrip("/")
        return base.replace("https://", "wss://").replace("http://", "ws://")

    def _at_capacity() -> bool:
        return len(registry) >= settings.max_concurrent_calls

    async def _serve(ws: WebSocket, make: Callable[[StarletteWs], Transport]) -> None:
        if _at_capacity():
            await ws.close(code=status.WS_1013_TRY_AGAIN_LATER)
            return
        await ws.accept()
        await run_call(make(StarletteWs(ws)), handler_factory, registry, limits)

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ok = not _at_capacity()
        return JSONResponse(
            {"ready": ok, "active_calls": len(registry), "capacity": settings.max_concurrent_calls},
            status_code=200 if ok else 503,
        )

    @app.get("/calls")
    async def calls() -> dict:
        return {"calls": registry.snapshot()}

    # ------------------------------------------------------------------ Twilio
    @app.post("/telephony/twilio/voice")
    async def twilio_voice(request: Request) -> Response:
        form = {k: str(v) for k, v in (await request.form()).items()}
        token = _secret(settings.twilio_auth_token)
        if token:
            url = (settings.public_base_url.rstrip("/") + request.url.path) if settings.public_base_url else str(request.url)
            if not validate_twilio_signature(token, url, form, request.headers.get("X-Twilio-Signature", "")):
                return Response(status_code=403)
        if _at_capacity():
            xml = say_hangup_twiml("We are experiencing high call volume. Please call again shortly.")
            return Response(xml, media_type="application/xml")
        call_sid = form.get("CallSid", "")
        params = {
            "from": form.get("From", ""),
            "to": form.get("To", ""),
            "direction": "outbound" if form.get("Direction", "").startswith("outbound") else "inbound",
        }
        for key in ("tenant", "campaign"):
            if request.query_params.get(key):
                params[key] = request.query_params[key]
        if limits.stream_secret and call_sid:
            params["token"] = stream_token(limits.stream_secret, call_sid)
        xml = connect_stream_twiml(f"{_ws_base(request)}/telephony/twilio/stream", params)
        return Response(xml, media_type="application/xml")

    @app.websocket("/telephony/twilio/stream")
    async def twilio_stream(ws: WebSocket) -> None:
        await _serve(ws, TwilioTransport)

    # ------------------------------------------------------------------ Exotel / Plivo
    @app.websocket("/telephony/exotel/stream")
    async def exotel_stream(ws: WebSocket) -> None:
        await _serve(ws, ExotelTransport)

    @app.post("/telephony/plivo/answer")
    async def plivo_answer(request: Request) -> Response:
        url = f"{_ws_base(request)}/telephony/plivo/stream"
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?><Response>'
            '<Stream bidirectional="true" keepCallAlive="true" '
            f'contentType="audio/x-mulaw;rate=8000">{url}</Stream></Response>'
        )
        return Response(xml, media_type="application/xml")

    @app.websocket("/telephony/plivo/stream")
    async def plivo_stream(ws: WebSocket) -> None:
        await _serve(ws, PlivoTransport)

    # ------------------------------------------------------------------ generic WS (sim, SIP bridge, softphone)
    @app.websocket("/telephony/ws")
    async def generic_ws(ws: WebSocket) -> None:
        required = _secret(settings.ws_token)
        if required and not hmac.compare_digest(ws.query_params.get("token", ""), required):
            await ws.close(code=status.WS_1008_POLICY_VIOLATION)
            return
        await _serve(ws, GenericWsTransport)

    return app
