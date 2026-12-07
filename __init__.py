"""Hermes context engine plugin: cache-TTL-aware automatic idle compaction."""

from __future__ import annotations

from typing import Any

from .capsule import (
    CAPSULE_BEGIN,
    CAPSULE_END,
    CAPSULE_VERSION,
    DEFAULT_CAPSULE_MAX_CHARS,
    DEFAULT_TOOL_ENVELOPE_TRIM_CHARS,
    HandoffCapsule,
    extract_handoff_capsule,
    parse_handoff_capsule,
    redact_secrets,
    render_handoff_capsule,
    strip_handoff_capsules,
    trim_tool_envelope,
    trim_tool_envelopes_in_messages,
)
from .config import (
    DEFAULT_THRESHOLD_TOKENS_CAP,
    IdleCompactConfig,
    coerce_threshold_tokens_cap,
    load_idle_compact_config,
)
from .engine import IdleCompactEngine, IdleDecision
from .ttl import TTL_1H_SECONDS, TTL_5M_SECONDS, resolve_cache_ttl_seconds

__all__ = [
    "CAPSULE_BEGIN",
    "CAPSULE_END",
    "CAPSULE_VERSION",
    "DEFAULT_CAPSULE_MAX_CHARS",
    "DEFAULT_THRESHOLD_TOKENS_CAP",
    "DEFAULT_TOOL_ENVELOPE_TRIM_CHARS",
    "HandoffCapsule",
    "IdleCompactConfig",
    "IdleCompactEngine",
    "IdleDecision",
    "TTL_1H_SECONDS",
    "TTL_5M_SECONDS",
    "coerce_threshold_tokens_cap",
    "extract_handoff_capsule",
    "format_idle_compact_status",
    "load_idle_compact_config",
    "parse_handoff_capsule",
    "redact_secrets",
    "register",
    "render_handoff_capsule",
    "resolve_cache_ttl_seconds",
    "strip_handoff_capsules",
    "trim_tool_envelope",
    "trim_tool_envelopes_in_messages",
]


def format_idle_compact_status(status: dict[str, Any]) -> str:
    """Format a concise human-readable summary for ``/idle-compact``."""
    ttl_s = int(status.get("resolved_ttl_seconds", 300) or 300)
    ttl_label = f"{ttl_s // 60}m" if ttl_s % 60 == 0 else f"{ttl_s}s"
    cap_val = status.get("threshold_tokens_cap")
    cap_label = f"{int(cap_val):,}" if isinstance(cap_val, int) and cap_val > 0 else "off"
    lines = [
        f"idle-compact ({'enabled' if status.get('enabled', True) else 'disabled'})",
        f"  provider/model: {status.get('provider', 'default')} / {status.get('model', 'unknown')}",
        (
            f"  cache TTL: {ttl_label} + {status.get('grace_seconds', 15)}s grace "
            f"[{status.get('ttl_source', 'default')}]"
        ),
        (
            f"  floors: min_tokens={int(status.get('min_tokens', 0)):,}, "
            f"min_growth={int(status.get('min_growth_tokens', 0)):,}, "
            f"threshold_cap={cap_label}"
        ),
        (
            f"  stats: idle_compactions={status.get('idle_compactions', 0)}, "
            f"fresh_resets={status.get('fresh_resets', 0)}, "
            f"capsules={status.get('capsules_emitted', 0)}, "
            f"tool_chars_trimmed={int(status.get('tool_chars_trimmed', 0)):,}, "
            f"est_tokens_saved={int(status.get('estimated_tokens_saved', 0)):,}"
        ),
    ]
    if status.get("last_decision"):
        lines.append(
            f"  last_check: {status['last_decision']} "
            f"(idle={status.get('last_idle_seconds', 0)}s)"
        )
    return "\n".join(lines)


def register(ctx: Any) -> None:
    """Register the ``idle-compact`` context engine and ``/idle-compact`` command."""
    engine = IdleCompactEngine()
    ctx.register_context_engine(engine)

    register_cmd = getattr(ctx, "register_command", None)
    if callable(register_cmd):

        def _handle_idle_compact_cmd(args: str = "", **kwargs: Any) -> str:
            session_agent = kwargs.get("session_agent")
            target = getattr(session_agent, "context_compressor", None)
            if isinstance(target, IdleCompactEngine) or hasattr(target, "idle_compactions"):
                status = target.get_status()
            else:
                status = engine.get_status()
            return format_idle_compact_status(status)

        try:
            register_cmd(
                "idle-compact",
                _handle_idle_compact_cmd,
                description="Show cache-TTL idle compaction status and active thresholds.",
            )
        except Exception:
            pass
