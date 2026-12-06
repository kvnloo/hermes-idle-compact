# idle-compact

Cache-TTL-aware automatic idle compaction for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

When you return to a conversation after its provider prompt cache has expired, `idle-compact` summarizes older middle turns **before** re-sending the stale cold prefix, saving uncached prompt-cache rewrite tokens while automatically respecting both **5-minute** (Gemini / Antigravity / OpenRouter / standard API) and **1-hour** (Claude subscription / DirectSDK) cache lifetimes.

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
  ttl_by_provider:
    antigravity-agy: 5m
    claude-subscription-directsdk-experimental: 1h
  ttl_by_model:
    gemini-pro-orchestrator-neon: 300
```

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
