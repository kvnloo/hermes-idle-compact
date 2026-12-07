"""Configuration loader for the idle-compact Hermes context engine plugin."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_ENABLED: bool = True
DEFAULT_IDLE_SECONDS: int = 0  # 0 = auto-resolve from provider/model/cache TTL
DEFAULT_GRACE_SECONDS: int = 15
DEFAULT_MIN_TOKENS: int = 32_000
DEFAULT_MIN_GROWTH_TOKENS: int = 16_000
DEFAULT_INCLUDE_MACHINE_PACED: bool = False
DEFAULT_FRESH_RESET_AFTER_SECONDS: int = 0
DEFAULT_THRESHOLD_TOKENS_CAP: int = 180_000
DEFAULT_HANDOFF_CAPSULE_ENABLED: bool = True
DEFAULT_TOOL_ENVELOPE_TRIM_CHARS: int = 2_500
DEFAULT_HANDOFF_CAPSULE_MAX_CHARS: int = 3_200


def coerce_threshold_tokens_cap(value: Any) -> Optional[int]:
    """Normalize a ``threshold_tokens`` cap to a positive int, or ``None`` for no cap.

    Matches ``ContextCompressor._coerce_threshold_tokens_cap`` semantics while safely
    coercing ints, finite floats, numeric strings, and ``None`` (rejecting booleans).
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        ivalue = int(value)
        return ivalue if ivalue > 0 else None
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            ivalue = int(raw)
        except ValueError:
            try:
                fvalue = float(raw)
            except ValueError:
                return None
            if not math.isfinite(fvalue):
                return None
            ivalue = int(fvalue)
        return ivalue if ivalue > 0 else None
    try:
        ivalue = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return ivalue if ivalue > 0 else None


def parse_duration_seconds(value: Any, default: Optional[int] = None) -> Optional[int]:
    """Parse an integer/float second value or duration string ('5m', '1h', '300s')."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            return default
        return int(round(value))
    if isinstance(value, str):
        raw = value.strip().lower()
        if not raw:
            return default
        multipliers = (("h", 3600), ("m", 60), ("s", 1))
        for suffix, mult in multipliers:
            if raw.endswith(suffix):
                num_str = raw[:-len(suffix)].strip()
                try:
                    parsed = float(num_str)
                except ValueError:
                    return default
                if not math.isfinite(parsed) or parsed < 0:
                    return default
                return int(round(parsed * mult))
        try:
            parsed = float(raw)
        except ValueError:
            return default
        if not math.isfinite(parsed) or parsed < 0:
            return default
        return int(round(parsed))
    return default


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return default


def _coerce_int(value: Any, default: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(minimum, parsed)


def _coerce_ttl_table(raw: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(raw, Mapping):
        return ()
    items: list[tuple[str, int]] = []
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        key = k.strip().lower()
        if not key:
            continue
        secs = parse_duration_seconds(v, None)
        if secs is not None and secs > 0:
            items.append((key, secs))
    return tuple(items)


@dataclass(frozen=True)
class IdleCompactConfig:
    """Validated settings read from the ``idle_compact`` block in config.yaml."""

    enabled: bool = DEFAULT_ENABLED
    idle_seconds: int = DEFAULT_IDLE_SECONDS
    grace_seconds: int = DEFAULT_GRACE_SECONDS
    min_tokens: int = DEFAULT_MIN_TOKENS
    min_growth_tokens: int = DEFAULT_MIN_GROWTH_TOKENS
    ttl_by_provider: tuple[tuple[str, int], ...] = ()
    ttl_by_model: tuple[tuple[str, int], ...] = ()
    include_machine_paced: bool = DEFAULT_INCLUDE_MACHINE_PACED
    fresh_reset_after_seconds: int = DEFAULT_FRESH_RESET_AFTER_SECONDS
    threshold_tokens_cap: Optional[int] = DEFAULT_THRESHOLD_TOKENS_CAP
    handoff_capsule_enabled: bool = DEFAULT_HANDOFF_CAPSULE_ENABLED
    tool_envelope_trim_chars: int = DEFAULT_TOOL_ENVELOPE_TRIM_CHARS
    handoff_capsule_max_chars: int = DEFAULT_HANDOFF_CAPSULE_MAX_CHARS

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> "IdleCompactConfig":
        """Build an ``IdleCompactConfig`` from a raw YAML mapping."""
        if not isinstance(raw, Mapping):
            return cls()
        idle_secs = parse_duration_seconds(raw.get("idle_seconds"), DEFAULT_IDLE_SECONDS)
        fresh_secs = parse_duration_seconds(
            raw.get("fresh_reset_after_seconds"), DEFAULT_FRESH_RESET_AFTER_SECONDS
        )
        if "threshold_tokens_cap" in raw:
            cap = coerce_threshold_tokens_cap(raw.get("threshold_tokens_cap"))
        elif "handoff_threshold_tokens_cap" in raw:
            cap = coerce_threshold_tokens_cap(raw.get("handoff_threshold_tokens_cap"))
        else:
            cap = DEFAULT_THRESHOLD_TOKENS_CAP
        return cls(
            enabled=_coerce_bool(raw.get("enabled"), DEFAULT_ENABLED),
            idle_seconds=max(0, idle_secs if idle_secs is not None else DEFAULT_IDLE_SECONDS),
            grace_seconds=_coerce_int(raw.get("grace_seconds"), DEFAULT_GRACE_SECONDS, minimum=0),
            min_tokens=_coerce_int(raw.get("min_tokens"), DEFAULT_MIN_TOKENS, minimum=0),
            min_growth_tokens=_coerce_int(
                raw.get("min_growth_tokens"), DEFAULT_MIN_GROWTH_TOKENS, minimum=0
            ),
            ttl_by_provider=_coerce_ttl_table(raw.get("ttl_by_provider")),
            ttl_by_model=_coerce_ttl_table(raw.get("ttl_by_model")),
            include_machine_paced=_coerce_bool(
                raw.get("include_machine_paced"), DEFAULT_INCLUDE_MACHINE_PACED
            ),
            fresh_reset_after_seconds=max(
                0, fresh_secs if fresh_secs is not None else DEFAULT_FRESH_RESET_AFTER_SECONDS
            ),
            threshold_tokens_cap=cap,
            handoff_capsule_enabled=_coerce_bool(
                raw.get("handoff_capsule_enabled"), DEFAULT_HANDOFF_CAPSULE_ENABLED
            ),
            tool_envelope_trim_chars=_coerce_int(
                raw.get("tool_envelope_trim_chars"),
                DEFAULT_TOOL_ENVELOPE_TRIM_CHARS,
                minimum=0,
            ),
            handoff_capsule_max_chars=_coerce_int(
                raw.get("handoff_capsule_max_chars"),
                DEFAULT_HANDOFF_CAPSULE_MAX_CHARS,
                minimum=0,
            ),
        )


def load_hermes_config_readonly() -> dict[str, Any]:
    """Read the active Hermes ``config.yaml`` without mutating state. Fails open to ``{}``."""
    try:
        from hermes_cli.config import load_config_readonly

        loaded = load_config_readonly()
        if isinstance(loaded, dict):
            return loaded
    except Exception as exc:
        logger.debug("idle-compact could not read Hermes config.yaml: %s", exc)
    return {}


def load_idle_compact_config(raw_config: Optional[Mapping[str, Any]] = None) -> IdleCompactConfig:
    """Resolve ``IdleCompactConfig`` from an explicit config dict or Hermes config.yaml."""
    cfg = raw_config if raw_config is not None else load_hermes_config_readonly()
    if not isinstance(cfg, Mapping):
        return IdleCompactConfig()
    section = cfg.get("idle_compact")
    if isinstance(section, Mapping):
        return IdleCompactConfig.from_mapping(section)
    # Direct mapping when keys are passed straight into tests/config loaders.
    known = {
        "enabled",
        "idle_seconds",
        "grace_seconds",
        "min_tokens",
        "min_growth_tokens",
        "ttl_by_provider",
        "ttl_by_model",
        "include_machine_paced",
        "fresh_reset_after_seconds",
        "threshold_tokens_cap",
        "handoff_threshold_tokens_cap",
        "handoff_capsule_enabled",
        "tool_envelope_trim_chars",
        "handoff_capsule_max_chars",
    }
    if any(k in cfg for k in known):
        return IdleCompactConfig.from_mapping(cfg)
    return IdleCompactConfig()
