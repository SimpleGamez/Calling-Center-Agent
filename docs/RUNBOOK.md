# Runbook

## Run locally

```bash
pip install -e ".[dev]"
voicecore                         # or: python -m voicecore.server
curl localhost:8080/healthz       # {"status":"ok"}
curl localhost:8080/readyz        # 503 when at max_concurrent_calls
curl localhost:8080/calls         # live calls
```

Configuration: `config/default.yaml`, overridden by `VC_*` environment variables
(e.g. `VC_PORT=9000`, `VC_LOG_JSON=false`). Secrets come only from env (see `.env.example`).

## Browser test phone

`http://<host>:8080/ui` (also `/`) is a softphone for manual testing. It speaks the generic WS
protocol (`/telephony/ws`). If `VC_WS_TOKEN` is set, paste the token into the page. Browsers
allow microphone access only on `localhost` or HTTPS, so for a remote server put it behind HTTPS
(e.g. a cloudflared tunnel). Disable it on internet-facing nodes: `VC_UI_ENABLED=false`.

## Resource limits (headroom)

By default the agent keeps **20% of CPU, RAM and VRAM free** for the rest of the machine (D-007).

```bash
curl localhost:8080/resources     # profile, budget, live usage, model-plan check
```

| Knob | Default | Effect |
|------|---------|--------|
| `VC_PROFILE` | `auto` | `gpu-4gb` / `gpu-16gb` / `cpu`, from `config/profiles/` |
| `VC_RESERVE_CPU` / `_RAM` / `_VRAM` | `0.20` | Share of the machine kept free (0.15 allowed) |
| `VC_CPU_AFFINITY` | `true` | Pin to floor(logical CPUs × (1 − reserve)) CPUs |
| `VC_RESOURCE_GUARD` | `true` | Refuse new calls while the machine is above the limits |
| `VC_DOCKER_CPUS` / `VC_DOCKER_MEM` | `9` / `6g` | Hard container caps |

With Docker Desktop on Windows, also apply `infra/wsl/wslconfig.example` to
`%UserProfile%\.wslconfig`, because the WSL VM otherwise takes up to half the RAM and all CPUs.

When `/readyz` returns 503 with a `ram` reason, other applications are using the memory.
Close them, or lower the profile's model footprint. The agent never evicts live calls to make room.

## Connect a Twilio number

1. Expose the server over HTTPS, e.g. `cloudflared tunnel --url http://localhost:8080` or `ngrok http 8080`.
2. Set `VC_PUBLIC_BASE_URL=https://<tunnel-host>` and `VC_TWILIO_AUTH_TOKEN=<token>`, plus
   `VC_STREAM_SECRET=<random>` in production. Restart.
3. In the Twilio console, set the number's **Voice → A call comes in** webhook to
   `POST https://<host>/telephony/twilio/voice` (add `?tenant=<name>` to pin a tenant).
4. Call the number. You should hear a beep, then your own voice echoed back. Press `#` to flush
   and `*` to hang up.

The webhook answers with `<Connect><Stream>` (bidirectional). The signature is validated when
`VC_TWILIO_AUTH_TOKEN` is set. If a proxy rewrites the host, `VC_PUBLIC_BASE_URL` must be the
exact URL Twilio calls, or validation fails with 403.

## Connect Exotel / Plivo (unverified adapters)

- **Exotel:** add a *Voicebot* applet to the flow with URL `wss://<host>/telephony/exotel/stream`.
- **Plivo:** set the application's Answer URL to `POST https://<host>/telephony/plivo/answer`.

Both adapters follow the providers' published protocols but have not been tested against
live accounts. On first use, check the server logs for `call.started` and confirm audio
flows both ways before routing real traffic.

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Twilio webhook returns 403 | `VC_PUBLIC_BASE_URL` must match the URL configured in Twilio exactly |
| Call connects, then drops immediately | Log `call.rejected_bad_token`: `VC_STREAM_SECRET` differs between webhook and stream hosts |
| One-way audio | Firewall or proxy blocking websocket upgrade; check that `wss://` is reachable |
| Call ends after 30 s of silence | `inbound_idle_timeout_s`; providers send media continuously, so this means the leg died |
