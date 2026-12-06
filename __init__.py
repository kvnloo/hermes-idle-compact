"""Hermes context engine plugin: cache-TTL-aware automatic idle compaction."""

from __future__ import annotations

from typing import Any

from .config import IdleCompactConfig, load_idle_compact_config
from .engine import IdleCompactEngine, IdleDecision
from .ttl import TTL_1H_SECONDS, TTL_5M_SECONDS, resolve_cache_ttl_seconds

__all__ = [
    "IdleCompactConfig",
    "IdleCompactEngine",
    "IdleDecision",
    "TTL_1H_SECONDS",
    "TTL_5M_SECONDS",
    "format_idle_compact_status",
    "load_idle_compact_config",
    "register",
    "resolve_cache_ttl_seconds",
]


def format_idle_compact_status(status: dict[str, Any]) -> str:
    """Format a concise human-readable summary for ``/idle-compact``."""
    ttl_s = int(status.get("resolved_ttl_seconds", 300) or 300)
    ttl_label = f"{ttl_s // 60}m" if ttl_s % 60 == 0 else f"{ttl_s}s"
    lines = [
        f"idle-compact ({'enabled' if status.get('enabled', True) else 'disabled'})",
        f"  provider/model: {status.get('provider', 'default')} / {status.get('model', 'unknown')}",
        (
            f"  cache TTL: {ttl_label} + {status.get('grace_seconds', 15)}s grace "
            f"[{status.get('ttl_source', 'default')}]"
        ),
        (
            f"  floors: min_tokens={int(status.get('min_tokens', 0)):,}, "
            f"min_growth={int(status.get('min_growth_tokens', 0)):,}"
        ),
        (
            f"  stats: idle_compactions={status.get('idle_compactions', 0)}, "
            f"fresh_resets={status.get('fresh_resets', 0)}, "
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
