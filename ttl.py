"""Prompt-cache TTL resolution per provider, model, response metadata, and config."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from .config import IdleCompactConfig, parse_duration_seconds

TTL_5M_SECONDS: int = 300
TTL_1H_SECONDS: int = 3600

# Providers that default to Anthropic's 1h subscription prompt cache unless overridden.
_SUBSCRIPTION_1H_PROVIDER_PREFIXES: tuple[str, ...] = (
    "claude-subscription",
    "claude_subscription",
    "directsdk",
)

# Providers/models that predominantly operate on 5m prompt cache windows.
_SHORT_5M_PREFIXES: tuple[str, ...] = (
    "antigravity",
    "gemini",
    "google",
    "openrouter",
    "anthropic",
    "openai",
    "codex",
    "nous",
    "copilot",
)


def _match_table(needle: str, table: tuple[tuple[str, int], ...]) -> Optional[int]:
    if not needle or not table:
        return None
    normalized = needle.strip().lower()
    if not normalized:
        return None
    # Exact match first, then longest matching prefix or substring.
    for key, secs in table:
        if normalized == key:
            return secs
    best: Optional[tuple[int, int]] = None
    for key, secs in table:
        if normalized.startswith(key) or key in normalized:
            candidate = (len(key), secs)
            if best is None or candidate[0] > best[0]:
                best = candidate
    return best[1] if best is not None else None


def extract_observed_cache_ttl_seconds(usage: Mapping[str, Any]) -> Optional[int]:
    """Infer an observed cache TTL (3600 or 300) from provider response usage metadata."""
    if not isinstance(usage, Mapping):
        return None

    def _positive(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0

    for container in (usage, usage.get("cache_creation"), usage.get("usage")):
        if not isinstance(container, Mapping):
            continue
        if _positive(container.get("ephemeral_1h_input_tokens")):
            return TTL_1H_SECONDS
        if _positive(container.get("ephemeral_5m_input_tokens")):
            return TTL_5M_SECONDS

    explicit_ms = usage.get("prompt_cache_ttl_ms") or usage.get("promptCacheTtlMs")
    if isinstance(explicit_ms, (int, float)) and not isinstance(explicit_ms, bool) and explicit_ms > 0:
        return max(1, int(round(explicit_ms / 1000.0)))

    explicit_s = parse_duration_seconds(
        usage.get("cache_ttl_seconds") or usage.get("prompt_cache_ttl"), None
    )
    if explicit_s is not None and explicit_s > 0:
        return explicit_s
    return None


def resolve_cache_ttl_seconds(
    *,
    provider: str = "",
    model: str = "",
    hermes_cfg: Optional[Mapping[str, Any]] = None,
    cfg: Optional[IdleCompactConfig] = None,
    observed_ttl_seconds: Optional[int] = None,
) -> tuple[int, str]:
    """Resolve the active prompt-cache TTL in seconds and a human-readable source label."""
    plugin_cfg = cfg or IdleCompactConfig()
    if plugin_cfg.idle_seconds > 0:
        return plugin_cfg.idle_seconds, "config.idle_seconds"

    model_match = _match_table(model, plugin_cfg.ttl_by_model)
    if model_match is not None:
        return model_match, "config.ttl_by_model"

    provider_match = _match_table(provider, plugin_cfg.ttl_by_provider)
    if provider_match is not None:
        return provider_match, "config.ttl_by_provider"

    if observed_ttl_seconds is not None and observed_ttl_seconds > 0:
        return observed_ttl_seconds, f"observed-usage:{observed_ttl_seconds}s"

    norm_provider = (provider or "").strip().lower()
    if any(norm_provider.startswith(p) for p in _SUBSCRIPTION_1H_PROVIDER_PREFIXES):
        return TTL_1H_SECONDS, "provider-default:claude-subscription-1h"

    if isinstance(hermes_cfg, Mapping):
        pc_cfg = hermes_cfg.get("prompt_caching")
        if isinstance(pc_cfg, Mapping):
            raw_ttl = pc_cfg.get("cache_ttl")
            parsed_ttl = parse_duration_seconds(raw_ttl, None)
            if parsed_ttl is not None and parsed_ttl > 0:
                return parsed_ttl, f"prompt_caching.cache_ttl={raw_ttl}"

    norm_model = (model or "").strip().lower()
    if any(norm_provider.startswith(p) or norm_model.startswith(p) for p in _SHORT_5M_PREFIXES):
        return TTL_5M_SECONDS, "provider-default:5m"

    return TTL_5M_SECONDS, "default:5m"
