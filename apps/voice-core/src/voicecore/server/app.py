"""HTTP + websocket entrypoints for every telephony provider."""

from __future__ import annotations

import hmac
from collections.abc import Callable
from pathlib import Path
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response, WebSocket, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from ..config import Settings, load_settings
from ..gateway import CallRegistry, SessionLimits, run_call, stream_token
from ..gateway.session import HandlerFactory
from ..pipelines import MODEL_PIPELINES, PIPELINES
from ..resources import (
    ModelPlanError,
    ResourceBudget,
    ResourceMonitor,
    check_model_plan,
    detect,
    plan_from_profile,
)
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


def build_monitor(settings: Settings) -> ResourceMonitor:
    budget = ResourceBudget.from_hardware(
        detect(), settings.reserve_cpu, settings.reserve_ram, settings.reserve_vram
    )
    return ResourceMonitor(budget, interval_s=settings.monitor_interval_s)


def model_plan_report(settings: Settings, monitor: ResourceMonitor) -> dict:
    """Check the profile's model plan against the budget. Raises only if this pipeline loads models."""
    vram, ram = plan_from_profile(settings.profile_data)
    available = (monitor.last or monitor.poll()).ram_available_mb
    try:
        return {"fits": True, **check_model_plan(monitor.budget, vram, ram, available)}
    except ModelPlanError as e:
        if settings.pipeline in MODEL_PIPELINES:
            raise
        return {"fits": False, "problems": str(e), "enforced": False}


def create_app(
    settings: Settings | None = None,
    handler_factory: HandlerFactory | None = None,
    monitor: ResourceMonitor | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    if handler_factory is None:
        if settings.pipeline not in PIPELINES:
            raise ValueError(f"unknown pipeline {settings.pipeline!r}; have {sorted(PIPELINES)}")
        handler_factory = PIPELINES[settings.pipeline]
    monitor = monitor or build_monitor(settings)
    plan = model_plan_report(settings, monitor)
    if not plan["fits"]:
        log.warning("resources.model_plan_exceeds_budget", profile=settings.profile, problems=plan["problems"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        log.info("resources.budget", profile=settings.profile, **monitor.budget.summary())
        if settings.resource_guard:
            monitor.start()
        yield
        await monitor.stop()

    app = FastAPI(title="voice-core", version="0.1.0", lifespan=lifespan)
    registry = CallRegistry()
    app.state.registry = registry
    app.state.settings = settings
    app.state.monitor = monitor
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

    def _refusal() -> str:
        """Why a new call must be refused right now ('' = admit)."""
        if len(registry) >= settings.max_concurrent_calls:
            return f"max_concurrent_calls={settings.max_concurrent_calls}"
        if settings.resource_guard:
            ok, why = monitor.admit_call()
            if not ok:
                return why
        return ""

    def _at_capacity() -> bool:
        return bool(_refusal())

    async def _serve(ws: WebSocket, make: Callable[[StarletteWs], Transport]) -> None:
        why = _refusal()
        if why:
            log.warning("call.refused", reason=why)
            await ws.close(code=status.WS_1013_TRY_AGAIN_LATER)
            return
        await ws.accept()
        await run_call(make(StarletteWs(ws)), handler_factory, registry, limits)

    # ------------------------------------------------------------------ browser test phone
    if settings.ui_enabled:
        softphone = Path(__file__).parent / "static" / "softphone.html"

        @app.get("/", include_in_schema=False)
        async def root() -> RedirectResponse:
            return RedirectResponse("/ui")

        @app.get("/ui", include_in_schema=False)
        async def ui() -> HTMLResponse:
            return HTMLResponse(softphone.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ health
    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        why = _refusal()
        return JSONResponse(
            {
                "ready": not why,
                "reason": why,
                "active_calls": len(registry),
                "capacity": settings.max_concurrent_calls,
                "pressure": monitor.level,
            },
            status_code=200 if not why else 503,
        )

    @app.get("/resources")
    async def resources() -> dict:
        return {"profile": settings.profile, **monitor.status(), "model_plan": plan}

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
