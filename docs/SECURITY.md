# Security, Privacy and Compliance

Status of each control. "Implemented" means covered by tests in this repo.

| Control | Status |
|---------|--------|
| Secrets only from env / secret manager; none in repo or YAML | Implemented (`Settings` reads `VC_*` env; `SecretStr`) |
| Twilio webhook signature validation (`X-Twilio-Signature`) | Implemented + tested (Twilio's reference vector) |
| Media stream bound to its webhook (HMAC stream token) | Implemented + tested (`VC_STREAM_SECRET`) |
| Generic websocket shared-token auth | Implemented + tested (`VC_WS_TOKEN`) |
| Max call duration, inbound idle timeout, node concurrency cap | Implemented |
| Container runs as non-root | Implemented (Dockerfile) |
| PII redaction, retention, encryption at rest, recording consent, rate limits, spend caps, TRAI/TCPA/GDPR hooks | *Planned (milestones d, e, f, i)* |

The compliance section, including what the operator must verify with counsel, is completed
in milestone (i).
