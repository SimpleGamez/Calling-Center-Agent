"""Runtime settings.

Precedence (lowest -> highest): config/default.yaml < config/profiles/<profile>.yaml
< VC_* environment variables < explicit overrides. Secrets come only from env.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


def config_dir() -> Path:
    if os.environ.get("VC_CONFIG_DIR"):
        return Path(os.environ["VC_CONFIG_DIR"])
    if os.environ.get("VC_CONFIG_FILE"):
        return Path(os.environ["VC_CONFIG_FILE"]).parent
    return REPO_ROOT / "config"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _flatten(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for section in ("server", "session", "resources"):
        out |= doc.get(section) or {}
    return out


def resolve_profile_name(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    from .resources.hardware import detect, pick_profile  # noqa: PLC0415

    return pick_profile(detect())


def load_profile(name: str) -> dict[str, Any]:
    path = config_dir() / "profiles" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"profile {name!r} not found at {path}")
    return _read_yaml(path)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VC_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    log_json: bool = True
    pipeline: str = "echo"
    #: Public base URL used in TwiML/XML stream URLs, e.g. https://voice.example.com
    public_base_url: str = ""
    #: serve the browser test phone at /ui (disable on internet-facing production nodes)
    ui_enabled: bool = True
    #: hardware profile in config/profiles/ ("auto" = detect)
    profile: str = "auto"

    # session limits
    max_call_duration_s: float = 1800.0
    inbound_idle_timeout_s: float = 30.0
    playback_lead_ms: int = 100
    max_concurrent_calls: int = 64

    # resource headroom (fraction of the machine kept free; see D-007)
    reserve_cpu: float = Field(0.20, ge=0.0, lt=1.0)
    reserve_ram: float = Field(0.20, ge=0.0, lt=1.0)
    reserve_vram: float = Field(0.20, ge=0.0, lt=1.0)
    monitor_interval_s: float = 2.0
    cpu_affinity: bool = True
    resource_guard: bool = True  # admission control on system CPU/RAM/VRAM

    # speech engines (pipeline=agent)
    engines: str = "real"  # real | fake (fake = deterministic stand-ins, no models)
    models_dir: str = ""  # default: <repo>/models
    llm_url: str = ""  # use an already-running llama-server instead of starting one
    llm_model: str = ""  # key in config/models.yaml (default: its llm.default)
    llm_port: int = 8090
    model_load_retry_s: float = 10.0

    # secrets (env only)
    twilio_auth_token: SecretStr | None = None
    stream_secret: SecretStr | None = None
    ws_token: SecretStr | None = None  # required on the generic /telephony/ws endpoint if set

    # resolved profile document (models, gpu plan); populated by load_settings
    profile_data: dict[str, Any] = Field(default_factory=dict)


def load_settings(**overrides: Any) -> Settings:
    base = _flatten(_read_yaml(Path(os.environ.get("VC_CONFIG_FILE", config_dir() / "default.yaml"))))
    requested = overrides.get("profile") or os.environ.get("VC_PROFILE") or base.get("profile", "auto")
    name = resolve_profile_name(requested)
    prof = load_profile(name)
    merged = base | _flatten(prof) | {"profile": name}
    # env vars win over yaml: only keep yaml keys that are not set in env
    yaml_only = {k: v for k, v in merged.items() if f"VC_{k.upper()}" not in os.environ}
    return Settings(**(yaml_only | {"profile_data": prof} | overrides))
