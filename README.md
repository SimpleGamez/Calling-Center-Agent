# Autonomous Full-Duplex Voice Call Center Agent

A self-hosted voice agent that answers and places phone calls, holds real-time
conversations with barge-in, resolves issues using tools and a per-company knowledge base,
and closes every call with a verified outcome. No human operator is involved at any point.

> **Status: milestone (a) of 10 is complete.** Telephony transports, streaming audio,
> paced and flushable playback, DTMF, and an echo pipeline work and are tested. The ASR,
> LLM, TTS, RAG and tool layers are not built yet. See [docs/PLAN.md](docs/PLAN.md) for
> progress.

## Quickstart

### Windows: one file

Double-click **`run.bat`** for a menu, or run it from a terminal:

| Command | What it does |
|---------|--------------|
| `run.bat check` | Everything: install (first time), run all tests, start the server, place a test call, show resource usage, stop |
| `run.bat setup` | Create `.venv` and install dependencies |
| `run.bat test` | Run the automated test suite |
| `run.bat start` | Start the server in its own window (port 8080; `set PORT=9000` to change it) |
| `run.bat call` | Place a test call; the reply is saved to `data
eply.wav` |
| `run.bat status` | Show CPU/RAM/GPU usage and the 20% headroom budget |
| `run.bat stop` | Stop the server |
| `run.bat ui` | Start the server and open the **browser test phone** |

### Browser test phone

Run `run.bat ui` (or start the server and open <http://127.0.0.1:8080/ui>). Click **Call agent**
and allow microphone access. The page streams your mic to the agent over the same websocket
protocol the telephony providers use, and plays the agent's audio back. It shows mic and agent
levels, first-audio latency, a DTMF keypad (`#` = flush/barge-in, `*` = agent hangs up), an
event log, a live server-resource panel with the headroom limits, and the server's live calls.
You can download the agent's audio as a WAV. Use headphones, or keep browser echo cancellation
on. The microphone only works on `localhost` or over HTTPS. Turn the page off in production
with `VC_UI_ENABLED=false`.

If a test call is **refused**, your PC has less than 20% RAM or CPU free. The agent is protecting
your headroom. Close some apps, or run `set VC_RESERVE_RAM=0.15` before `run.bat start`.

### Any OS

```bash
# Docker (needs a running Docker daemon)
docker compose up --build
python scripts/ws_call.py --url ws://localhost:8080/telephony/ws --seconds 2 --out reply.wav

# Or without Docker (Python 3.11+)
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
voicecore                                         # serves on :8080
```

`ws_call.py` streams a tone (or `--wav file.wav`) as a caller and records what the agent
sends back. With the echo pipeline you hear a ready beep and then your own audio.
DTMF `#` flushes playback (the barge-in primitive) and `*` hangs up.

**Resource use:** the agent detects your hardware, picks a profile, and keeps 20% of CPU,
RAM and GPU memory free (configurable). See the *Resource limits* section of
[docs/RUNBOOK.md](docs/RUNBOOK.md). Check `curl localhost:8080/resources`.

To connect a real phone number (Twilio, Exotel, Plivo), see [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Layout

| Path | Contents |
|------|----------|
| `apps/voice-core` | Streaming pipeline: transports, media gateway, playback, call sessions (and later ASR/TTS/turn manager) |
| `config/` | Global defaults (`default.yaml`); env vars `VC_*` override |
| `infra/` | Dockerfiles; later k8s manifests |
| `scripts/` | Dev tools (`ws_call.py` test caller) |
| `docs/` | [PLAN](docs/PLAN.md), [DECISIONS](docs/DECISIONS.md), [ARCHITECTURE](docs/ARCHITECTURE.md), [RUNBOOK](docs/RUNBOOK.md), [SECURITY](docs/SECURITY.md) |

`apps/tools`, `apps/campaigns`, `apps/analyzer`, `apps/ingest`, `apps/dashboard`, `tenants/`
and `evals/` arrive with their milestones.
