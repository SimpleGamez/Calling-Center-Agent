"""Runtime settings. Env vars (prefix VC_) override `config/default.yaml`. No secrets in files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


def _yaml_defaults() -> dict[str, Any]:
    path = Path(os.environ.get("VC_CONFIG_FILE", REPO_ROOT / "config" / "default.yaml"))
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("server", {}) | data.get("session", {})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VC_", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"
    log_json: bool = True
    pipeline: str = "echo"
    #: Public base URL used in TwiML/XML stream URLs, e.g. https://voice.example.com
    public_base_url: str = ""

    # session limits
    max_call_duration_s: float = 1800.0
    inbound_idle_timeout_s: float = 30.0
    playback_lead_ms: int = 100
    max_concurrent_calls: int = 64

    # secrets (env only)
    twilio_auth_token: SecretStr | None = None
    stream_secret: SecretStr | None = None
    ws_token: SecretStr | None = None  # required on the generic /telephony/ws endpoint if set


def load_settings(**overrides: Any) -> Settings:
    base = _yaml_defaults()
    # env vars win over yaml: only use yaml for keys not present in env
    yaml_only = {k: v for k, v in base.items() if f"VC_{k.upper()}" not in os.environ}
    return Settings(**(yaml_only | overrides))
