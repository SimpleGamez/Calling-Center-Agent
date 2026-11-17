"""`python -m voicecore.server` / `voicecore` console script."""

from __future__ import annotations

import uvicorn

from ..config import load_settings
from ..logsetup import configure_logging
from .app import create_app


def main() -> None:
    settings = load_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level.lower(), ws_ping_interval=20)


if __name__ == "__main__":
    main()
