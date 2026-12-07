# idle-compact

Cache-TTL-aware automatic idle compaction, 180k mid-turn threshold cap, deterministic zero-LLM handoff capsules, and JSON tool-envelope trimming for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

When you return to a conversation after its provider prompt cache has expired — or when a long coding session crosses the configured token threshold cap (default `180,000` tokens) — `idle-compact`:

1. **Extracts a deterministic zero-LLM `[HANDOFF_CAPSULE v1]`** preserving verbatim owner asks, explicit decisions & constraints, active file/branch/PR/commit artifacts, unresolved blockers, and latest verification receipts (with built-in secret redaction and lossless multi-round carryover across consecutive compactions).
2. **Deterministically trims oversized `role="tool"` JSON/stdout payloads** (default `> 2,500` chars) before summarization while keeping structural keys (`ok`, `success`, `status`, `exit_code`, `error`, `stderr`, `path`, `file`, `command`, `url`, `pr_url`) plus head/tail previews and exact `[trimmed N chars]` markers.
3. **Respects provider prompt-cache lifetimes** automatically (**5m** Gemini/Antigravity/OpenRouter/API vs **1h** Claude subscription/DirectSDK) and supports Hermes live compression config hot-reload (`threshold_tokens_cap` & `_coerce_threshold_tokens_cap`).

## Why this exists

- Hermes's built-in `compression.idle_compact_after_seconds` is a single static timer (`0` by default): setting `300` breaks warm 1-hour Claude subscription caches prematurely, while setting `3600` misses 5-minute Gemini/OpenRouter caches.
- Hermes's `prompt_cache_lifecycle` keep-alives skip external/plugin transports without `effective_output_cap` (such as `claude-subscription-directsdk-experimental` and `antigravity-agy`).
- Existing reset plugins (like `fresh-context`) perform a multi-hour zero-LLM hard wipe; `idle-compact` runs Hermes's own LLM context summarizer right when your prompt cache expires, keeping full summary continuity and normal threshold/manual `/compress` behavior intact.

## Install

```bash
hermes plugins install kvnloo/hermes-idle-compact
```

Enable as your Hermes context engine in `~/.hermes/config.yaml` (or `~/.hermes/profiles/<profile>/config.yaml`):

```yaml
context:
  engine: idle-compact

idle_compact:
  min_tokens: 32000
  min_growth_tokens: 16000
  grace_seconds: 15
```

Keep `compression.idle_compact_after_seconds: 0` (the Hermes default) so two idle triggers do not overlap.

## How TTL resolution works

Precedence from highest to lowest:

1. `idle_compact.idle_seconds` (if `> 0`)
2. `idle_compact.ttl_by_model` (exact or longest prefix match, e.g. `gemini-4-neon: 300`)
3. `idle_compact.ttl_by_provider` (exact or longest prefix match, e.g. `antigravity-agy: 300`, `claude-subscription-directsdk-experimental: 3600`)
4. Observed response metadata (`ephemeral_1h_input_tokens` → `3600s`, `ephemeral_5m_input_tokens` → `300s`, `prompt_cache_ttl_ms`)
5. Provider defaults (`claude-subscription*` → `3600s`; `prompt_caching.cache_ttl`; `antigravity*` / `gemini*` / `openrouter*` / `anthropic*` / `openai*` / fallback → `300s`)

## Configuration reference

```yaml
idle_compact:
  enabled: true
  idle_seconds: 0                 # 0 = auto per provider/model/cache_ttl
  grace_seconds: 15               # buffer above TTL before triggering
  min_tokens: 32000               # skip small chats where cold reload is cheap
  min_growth_tokens: 16000        # require growth since previous compaction
  include_machine_paced: false    # skip cron / oneshot / subagent / api_server
  fresh_reset_after_seconds: 0    # optional multi-hour zero-LLM hard reset (0 = off)
  threshold_tokens_cap: 180000    # 180k mid-turn auto-handoff cap (null or 0 = ratio only; alias: handoff_threshold_tokens_cap)
  handoff_capsule_enabled: true   # inject deterministic [HANDOFF_CAPSULE v1] across compactions
  handoff_capsule_max_chars: 3200 # character budget for rendered handoff capsule
  tool_envelope_trim_chars: 2500  # trim oversized role="tool" JSON/stdout payloads before summarization (0 = off)
  ttl_by_provider:
    antigravity-agy: 5m
    claude-subscription-directsdk-experimental: 1h
  ttl_by_model:
    gemini-pro-orchestrator-neon: 300
```

## Deterministic Handoff Capsule & Tool-Envelope Trimming

- **Multi-compaction carryover:** On every compaction (idle-gap, 180k threshold, manual `/compress`, or optional fresh reset), `idle-compact` parses any prior `[HANDOFF_CAPSULE v1]` block in the transcript and merges it before applying anchor+recency caps — so Turn-1 owner asks and standing constraints survive 3, 5, or 10+ consecutive compactions even if an LLM summarizer drops them.
- **Secret redaction:** API keys (`sk-ant-...`, `sk-...`, `ghp_...`, `AIza...`, JWTs), `Authorization: Bearer` headers, URL credentials, private keys, and secret assignments are redacted deterministically before capsule rendering while preserving non-secret numeric knobs like `threshold_tokens: 180000`.
- **JSON tool-envelope trimmer:** Oversized `role="tool"` JSON objects keep structural metadata keys intact and replace bloated payload fields (`stdout`, `output`, `items`, etc.) with head+tail previews and `[trimmed N chars]` markers before summarization.
- **Live config reload compatibility:** Exposes `threshold_tokens_cap`, `_coerce_threshold_tokens_cap`, and forwarded `ContextCompressor` settings so Hermes's `tui_gateway/session_compression.py` hot-reload path works cleanly without `AttributeError`.

Inspect active settings and savings anytime in chat with `/idle-compact`.

## Disclosure

- **No network calls, no shell commands, no background processes, no credentials, no telemetry.**
- Reads your active Hermes `config.yaml` read-only via `hermes_cli.config.load_config_readonly` and (when live in-memory message dicts omit `timestamp`) reads persisted transcript row timestamps read-only via Hermes's bound `persistence.messages.read_transcript`.
- Wraps Hermes's internal `agent.context_compressor.ContextCompressor` (`_build_default_compressor`) so normal threshold-based compression and manual `/compress` continue unchanged; fails open cleanly (`should_compress_preflight -> False`) if an internal Hermes change breaks an attribute or method.
- When an idle return qualifies, invokes Hermes's normal configured compaction pipeline (which calls your configured auxiliary/compression model).

## Development & Tests

```bash
PYTHONPATH=/path/to/hermes-agent python3 -m unittest discover -s tests -v
hermes plugins validate .
```

## License

MIT
