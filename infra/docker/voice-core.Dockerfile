# CPU image for the voice core (milestone a: transport + echo pipeline).
# GPU model servers get their own images in later milestones (see docs/DECISIONS.md).
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd --create-home --uid 10001 app
COPY pyproject.toml README.md ./
COPY apps/voice-core apps/voice-core
COPY config config
RUN pip install --upgrade pip && pip install .
USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=3 CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz').status==200 else 1)"
ENV VC_CONFIG_FILE=/app/config/default.yaml
CMD ["voicecore"]
