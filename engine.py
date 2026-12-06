"""IdleCompactEngine: cache-TTL-aware automatic idle compaction for Hermes Agent."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from agent.context_engine import ContextEngine

from .config import IdleCompactConfig, load_hermes_config_readonly, load_idle_compact_config
from .ttl import extract_observed_cache_ttl_seconds, resolve_cache_ttl_seconds

logger = logging.getLogger(__name__)

_SYNTHETIC_FLAGS: tuple[str, ...] = (
    "_todo_snapshot_synthetic",
    "_empty_recovery_synthetic",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
    "_compressed_summary",
)

_NON_HUMAN_PREFIXES: tuple[str, ...] = (
    "[CONTEXT COMPACTION",
    "[CONTEXT SUMMARY]:",
    "[IDLE COMPACTION HANDOFF]",
    '[Cronjob "',
    "[IMPORTANT: Background process ",
    "[System:",
    "[Your active task list was preserved across context compression]",
    "Continue from the compressed conversation context above.",
    "Message from 🤖 ",
)

_MACHINE_PACED_SOURCES: frozenset[str] = frozenset(
    {
        "cron",
        "oneshot",
        "subagent",
        "api_server",
        "webhook",
        "tool",
    }
)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                txt = block.get("text") or block.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _is_synthetic_message(msg: Mapping[str, Any]) -> bool:
    if any(bool(msg.get(flag)) for flag in _SYNTHETIC_FLAGS):
        return True
    if msg.get("role") != "user":
        return False
    display_kind = str(msg.get("_display_kind") or "").strip().lower()
    if display_kind and display_kind not in {"", "steer"}:
        return True
    text = _extract_text(msg.get("content")).lstrip()
    return any(text.startswith(prefix) for prefix in _NON_HUMAN_PREFIXES)


def _is_compaction_summary(msg: Mapping[str, Any]) -> bool:
    if bool(msg.get("_compressed_summary")):
        return True
    text = _extract_text(msg.get("content")).lstrip()
    return text.startswith("[CONTEXT SUMMARY]:") or text.startswith("[CONTEXT COMPACTION")


def _rough_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        try:
            total_chars += len(json.dumps(msg, ensure_ascii=False, default=str))
        except Exception:
            total_chars += len(_extract_text(msg.get("content"))) + 32
    return max(0, total_chars // 4)


def _valid_timestamp(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def _find_incoming_user_index(messages: list[dict[str, Any]]) -> Optional[int]:
    """Return index of the unanswered real user turn at the tail of ``messages``, or None."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        if role == "assistant" and not _is_compaction_summary(msg):
            return None
        if role == "user" and not _is_synthetic_message(msg):
            return idx
    return None


def _has_pending_tool_calls(messages: list[dict[str, Any]], end_idx: int) -> bool:
    pending_ids: set[str] = set()
    anonymous_pending = False
    for msg in messages[:end_idx]:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        if role == "assistant":
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                for tc in tool_calls:
                    tc_id = tc.get("id") if isinstance(tc, Mapping) else None
                    if isinstance(tc_id, str) and tc_id:
                        pending_ids.add(tc_id)
                    else:
                        anonymous_pending = True
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if isinstance(tc_id, str) and tc_id in pending_ids:
                pending_ids.discard(tc_id)
            else:
                anonymous_pending = False
    return bool(pending_ids or anonymous_pending)


def _clean_copy(msg: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(msg)
    copied.pop("_db_persisted", None)
    return copied


def _find_last_visible_assistant_reply(
    messages: list[dict[str, Any]], end_idx: int
) -> tuple[Optional[int], Optional[dict[str, Any]]]:
    for idx in range(end_idx - 1, -1, -1):
        msg = messages[idx]
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") == "assistant" and not msg.get("tool_calls") and not _is_compaction_summary(msg):
            if _extract_text(msg.get("content")).strip():
                return idx, dict(msg)
    return None, None


def _build_default_compressor(
    *,
    model: str,
    context_length: int,
    hermes_cfg: Mapping[str, Any],
) -> ContextEngine:
    # ContextCompressor is imported lazily inside the wrapper constructor because ContextEngine
    # plugins wrap Hermes's built-in summarizer rather than reimplementing summary prompts.
    import inspect
    from agent.context_compressor import ContextCompressor

    comp_cfg = hermes_cfg.get("compression")
    if not isinstance(comp_cfg, Mapping):
        comp_cfg = {}

    effective_model = model.strip()
    if not effective_model:
        model_cfg = hermes_cfg.get("model")
        if isinstance(model_cfg, str) and model_cfg.strip():
            effective_model = model_cfg.strip()
        elif isinstance(model_cfg, Mapping):
            effective_model = str(model_cfg.get("default") or model_cfg.get("model") or "unknown")
        else:
            effective_model = "unknown"

    candidates: dict[str, Any] = {
        "model": effective_model,
        "threshold_percent": float(comp_cfg.get("threshold", 0.50) or 0.50),
        "protect_first_n": int(comp_cfg.get("protect_first_n", 3) or 3),
        "protect_last_n": int(comp_cfg.get("protect_last_n", 20) or 20),
        "summary_target_ratio": float(comp_cfg.get("target_ratio", 0.20) or 0.20),
        "quiet_mode": True,
        "config_context_length": context_length if context_length > 0 else None,
        "abort_on_summary_failure": bool(comp_cfg.get("abort_on_summary_failure", False)),
        "model_thresholds": dict(comp_cfg.get("model_thresholds") or {})
        if isinstance(comp_cfg.get("model_thresholds"), Mapping)
        else {},
        "threshold_tokens_cap": comp_cfg.get("threshold_tokens"),
        "min_tail_user_messages": int(comp_cfg.get("min_tail_user_messages", 1) or 1),
        "tail_mode": str(comp_cfg.get("tail_mode", "lean") or "lean"),
    }
    try:
        sig = inspect.signature(ContextCompressor.__init__)
        filtered = {k: v for k, v in candidates.items() if k in sig.parameters}
    except Exception:
        filtered = candidates
    return ContextCompressor(**filtered)


@dataclass(frozen=True)
class IdleDecision:
    """Snapshot of the most recent preflight idle-compaction evaluation."""

    should_compact: bool
    reason: str
    idle_seconds: float
    ttl_seconds: int
    ttl_source: str
    effective_threshold_seconds: int
    estimated_tokens: int
    stretch_key: Optional[tuple[float, int]] = None
    fresh_reset: bool = False


class IdleCompactEngine(ContextEngine):
    """Wraps Hermes's ``ContextCompressor`` and adds cache-TTL-aware idle compaction."""

    # Keep outer preflight bounds at 0 so sub-threshold idle chats still reach
    # should_compress_preflight() inside Hermes's turn prologue.
    protect_first_n: int = 0
    protect_last_n: int = 0
    emit_automatic_compaction_status: bool = False

    def __init__(
        self,
        *,
        config: Optional[IdleCompactConfig] = None,
        compressor: Optional[ContextEngine] = None,
        hermes_cfg: Optional[Mapping[str, Any]] = None,
        clock: Callable[[], float] = time.time,
        context_length: int = 200_000,
        model: str = "",
        provider: str = "",
    ) -> None:
        self._lock = threading.RLock()
        self._hermes_cfg: dict[str, Any] = (
            dict(hermes_cfg) if hermes_cfg is not None else load_hermes_config_readonly()
        )
        self.config: IdleCompactConfig = (
            config if config is not None else load_idle_compact_config(self._hermes_cfg)
        )
        self._compressor: ContextEngine = (
            compressor
            if compressor is not None
            else _build_default_compressor(
                model=model,
                context_length=context_length,
                hermes_cfg=self._hermes_cfg,
            )
        )
        self._clock: Callable[[], float] = clock
        self._model: str = model or str(getattr(self._compressor, "model", "") or "")
        self._provider: str = provider
        self._api_mode: str = ""
        self._platform: str = ""
        self._source: str = ""
        self._session_id: str = ""
        self._session_key: str = ""
        self._session_db: Any = None
        self._persistence: Any = None
        self._observed_ttl_seconds: Optional[int] = None
        self._pending_decision: Optional[IdleDecision] = None
        self._last_decision: Optional[IdleDecision] = None
        self._latched_stretch: Optional[tuple[float, int]] = None
        self.idle_compactions: int = 0
        self.fresh_resets: int = 0
        self.estimated_tokens_saved: int = 0
        self.model_thresholds: dict[str, float] = dict(
            getattr(self._compressor, "model_thresholds", {}) or {}
        )

    @property
    def name(self) -> str:
        return "idle-compact"

    # ── Forwarded state read/written by Hermes's compressor/lifecycle machinery ──

    @property
    def last_prompt_tokens(self) -> int:
        val = getattr(self._compressor, "last_prompt_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @last_prompt_tokens.setter
    def last_prompt_tokens(self, value: int) -> None:
        if hasattr(self._compressor, "last_prompt_tokens"):
            self._compressor.last_prompt_tokens = value

    @property
    def last_completion_tokens(self) -> int:
        val = getattr(self._compressor, "last_completion_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @last_completion_tokens.setter
    def last_completion_tokens(self, value: int) -> None:
        if hasattr(self._compressor, "last_completion_tokens"):
            self._compressor.last_completion_tokens = value

    @property
    def last_total_tokens(self) -> int:
        val = getattr(self._compressor, "last_total_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @last_total_tokens.setter
    def last_total_tokens(self, value: int) -> None:
        if hasattr(self._compressor, "last_total_tokens"):
            self._compressor.last_total_tokens = value

    @property
    def threshold_tokens(self) -> int:
        val = getattr(self._compressor, "threshold_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        if hasattr(self._compressor, "threshold_tokens"):
            self._compressor.threshold_tokens = value

    @property
    def context_length(self) -> int:
        val = getattr(self._compressor, "context_length", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @context_length.setter
    def context_length(self, value: int) -> None:
        if hasattr(self._compressor, "context_length"):
            self._compressor.context_length = value

    @property
    def compression_count(self) -> int:
        val = getattr(self._compressor, "compression_count", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @compression_count.setter
    def compression_count(self, value: int) -> None:
        if hasattr(self._compressor, "compression_count"):
            self._compressor.compression_count = value

    @property
    def threshold_percent(self) -> float:
        return float(getattr(self._compressor, "threshold_percent", 0.50) or 0.50)

    @threshold_percent.setter
    def threshold_percent(self, value: float) -> None:
        if hasattr(self._compressor, "threshold_percent"):
            self._compressor.threshold_percent = value

    @property
    def awaiting_real_usage_after_compression(self) -> bool:
        return bool(getattr(self._compressor, "awaiting_real_usage_after_compression", False))

    @awaiting_real_usage_after_compression.setter
    def awaiting_real_usage_after_compression(self, value: bool) -> None:
        if hasattr(self._compressor, "awaiting_real_usage_after_compression"):
            self._compressor.awaiting_real_usage_after_compression = value

    @property
    def last_compression_rough_tokens(self) -> int:
        val = getattr(self._compressor, "last_compression_rough_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @last_compression_rough_tokens.setter
    def last_compression_rough_tokens(self, value: int) -> None:
        if hasattr(self._compressor, "last_compression_rough_tokens"):
            self._compressor.last_compression_rough_tokens = value

    @property
    def last_real_prompt_tokens(self) -> int:
        val = getattr(self._compressor, "last_real_prompt_tokens", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @property
    def summary_target_ratio(self) -> float:
        return float(getattr(self._compressor, "summary_target_ratio", 0.20) or 0.20)

    @summary_target_ratio.setter
    def summary_target_ratio(self, value: float) -> None:
        if hasattr(self._compressor, "summary_target_ratio"):
            self._compressor.summary_target_ratio = value

    @property
    def tail_mode(self) -> str:
        return str(getattr(self._compressor, "tail_mode", "lean") or "lean")

    @tail_mode.setter
    def tail_mode(self, value: str) -> None:
        if hasattr(self._compressor, "tail_mode"):
            self._compressor.tail_mode = value

    @property
    def tail_token_budget(self) -> int:
        val = getattr(self._compressor, "tail_token_budget", 0)
        return val if isinstance(val, int) and not isinstance(val, bool) else 0

    @tail_token_budget.setter
    def tail_token_budget(self, value: int) -> None:
        if hasattr(self._compressor, "tail_token_budget"):
            self._compressor.tail_token_budget = value

    @property
    def _is_context_summary_message(self) -> Callable[[Any], bool]:
        fn = getattr(self._compressor, "_is_context_summary_message", None)
        return fn if callable(fn) else _is_compaction_summary

    @property
    def _last_compression_made_progress(self) -> bool:
        return bool(getattr(self._compressor, "_last_compression_made_progress", False))

    @_last_compression_made_progress.setter
    def _last_compression_made_progress(self, value: bool) -> None:
        if hasattr(self._compressor, "_last_compression_made_progress"):
            self._compressor._last_compression_made_progress = value

    @property
    def _last_summary_fallback_used(self) -> bool:
        return bool(getattr(self._compressor, "_last_summary_fallback_used", False))

    @property
    def _last_feasibility_skip(self) -> bool:
        return bool(getattr(self._compressor, "_last_feasibility_skip", False))

    def get_active_compression_failure_cooldown(self) -> Any:
        fn = getattr(self._compressor, "get_active_compression_failure_cooldown", None)
        return fn() if callable(fn) else None

    def lift_structural_backoff_if_grown(self, n_messages: int) -> None:
        fn = getattr(self._compressor, "lift_structural_backoff_if_grown", None)
        if callable(fn):
            fn(n_messages)

    def snapshot_preflight_display_tokens(self) -> int:
        fn = getattr(self._compressor, "snapshot_preflight_display_tokens", None)
        if callable(fn):
            return int(fn())
        return self.last_prompt_tokens

    def maybe_seed_preflight_display_tokens(self, preflight_tokens: int) -> None:
        fn = getattr(self._compressor, "maybe_seed_preflight_display_tokens", None)
        if callable(fn):
            fn(preflight_tokens)

    def rollback_interrupted_preflight_display_tokens(self, snapshot: int) -> None:
        fn = getattr(self._compressor, "rollback_interrupted_preflight_display_tokens", None)
        if callable(fn):
            fn(snapshot)

    def note_usage_less_response(self) -> None:
        fn = getattr(self._compressor, "note_usage_less_response", None)
        if callable(fn):
            fn()

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        return bool(self._compressor.should_defer_preflight_to_real_usage(rough_tokens))

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        return bool(self._compressor.has_content_to_compress(messages))

    def prune_tool_results_only(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        *,
        cold_cache: bool = False,
        turn_start: Optional[int] = None,
    ) -> tuple[list[dict[str, Any]], int]:
        fn = getattr(self._compressor, "prune_tool_results_only", None)
        if not callable(fn):
            return messages, 0
        result = fn(messages, current_tokens, cold_cache=cold_cache, turn_start=turn_start)
        self._sync_from_compressor()
        return result

    def _sync_from_compressor(self) -> None:
        # Properties above read directly from self._compressor dynamically.
        return None

    def bind_session_state(
        self,
        session_db: Any = None,
        session_id: str = "",
        *,
        persistence: Any = None,
    ) -> None:
        with self._lock:
            self._session_db = session_db
            self._session_id = session_id or self._session_id
            self._persistence = persistence
        fn = getattr(self._compressor, "bind_session_state", None)
        if callable(fn):
            try:
                fn(session_db=session_db, session_id=session_id, persistence=persistence)
            except Exception as exc:
                logger.debug("idle-compact bind_session_state forward failed: %s", exc)

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        with self._lock:
            self._session_id = session_id or self._session_id
            for key in ("conversation_id", "session_key"):
                val = kwargs.get(key)
                if isinstance(val, str) and val:
                    self._session_key = val
                    break
            if isinstance(kwargs.get("platform"), str):
                self._platform = str(kwargs["platform"])
            if isinstance(kwargs.get("source"), str):
                self._source = str(kwargs["source"])
            if kwargs.get("persistence") is not None:
                self._persistence = kwargs["persistence"]
            if kwargs.get("session_db") is not None:
                self._session_db = kwargs["session_db"]
        try:
            self._compressor.on_session_start(session_id, **kwargs)
        except Exception as exc:
            logger.debug("idle-compact on_session_start forward failed: %s", exc)
        self._sync_from_compressor()

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        try:
            self._compressor.on_session_end(session_id, messages)
        except Exception as exc:
            logger.debug("idle-compact on_session_end forward failed: %s", exc)

    def on_session_reset(self) -> None:
        with self._lock:
            self._pending_decision = None
            self._last_decision = None
            self._latched_stretch = None
            self._observed_ttl_seconds = None
        self._compressor.on_session_reset()
        self._sync_from_compressor()

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
    ) -> None:
        with self._lock:
            self._model = model or self._model
            if provider:
                self._provider = provider
            if api_mode:
                self._api_mode = api_mode
        if hasattr(self._compressor, "model_thresholds"):
            self._compressor.model_thresholds = dict(self.model_thresholds)
        self._compressor.update_model(
            model=model,
            context_length=context_length,
            base_url=base_url,
            api_key=api_key,
            provider=provider,
            api_mode=api_mode,
        )
        self._sync_from_compressor()

    def update_from_response(self, usage: dict[str, Any]) -> None:
        try:
            observed = extract_observed_cache_ttl_seconds(usage)
            if observed is not None:
                with self._lock:
                    self._observed_ttl_seconds = observed
            self._compressor.update_from_response(usage)
            self._sync_from_compressor()
        except Exception as exc:
            logger.warning("idle-compact update_from_response failed: %s", exc)

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        try:
            return bool(self._compressor.should_compress(prompt_tokens))
        except Exception as exc:
            logger.warning("idle-compact should_compress failed; failing open: %s", exc)
            return False

    def should_compress_info(
        self, prompt_tokens: Optional[int] = None
    ) -> tuple[bool, Optional[str]]:
        try:
            return self._compressor.should_compress_info(prompt_tokens)
        except Exception as exc:
            logger.warning("idle-compact should_compress_info failed; failing open: %s", exc)
            return False, None

    def _resolved_ttl(self) -> tuple[int, str]:
        return resolve_cache_ttl_seconds(
            provider=self._provider,
            model=self._model,
            hermes_cfg=self._hermes_cfg,
            cfg=self.config,
            observed_ttl_seconds=self._observed_ttl_seconds,
        )

    def _is_machine_paced(self) -> bool:
        if self.config.include_machine_paced:
            return False
        for candidate in (self._source, self._platform):
            norm = (candidate or "").strip().lower()
            if norm in _MACHINE_PACED_SOURCES:
                return True
        try:
            from hermes_cli.plugin_session import fork_origin, in_delegated_child, session_source

            if in_delegated_child() or bool(fork_origin()):
                return True
            src = (session_source() or "").strip().lower()
            if src in _MACHINE_PACED_SOURCES:
                return True
        except Exception:
            pass
        return False

    def _read_timestamp_lookup(self) -> dict[str, float]:
        if self._persistence is None or not self._session_id:
            return {}
        try:
            rows = self._persistence.messages.read_transcript(self._session_id)
            lookup: dict[str, float] = {}
            for row in rows:
                uid = getattr(row, "message_uid", None)
                ts = _valid_timestamp(getattr(row, "timestamp", None))
                if isinstance(uid, str) and uid and ts is not None:
                    lookup[uid] = ts
            return lookup
        except Exception as exc:
            logger.debug("idle-compact transcript timestamp lookup skipped: %s", exc)
            return {}

    def _find_reference_timestamp(
        self, messages: list[dict[str, Any]], end_idx: int
    ) -> Optional[float]:
        newest: Optional[float] = None
        needs_lookup = False
        for msg in messages[:end_idx]:
            if not isinstance(msg, Mapping):
                continue
            ts = _valid_timestamp(msg.get("timestamp"))
            if ts is not None:
                if newest is None or ts > newest:
                    newest = ts
            elif msg.get("role") in ("user", "assistant") and msg.get("message_uid"):
                needs_lookup = True
        if newest is not None or not needs_lookup:
            return newest
        lookup = self._read_timestamp_lookup()
        for msg in messages[:end_idx]:
            if not isinstance(msg, Mapping):
                continue
            uid = msg.get("message_uid")
            if isinstance(uid, str) and uid in lookup:
                ts = lookup[uid]
                if newest is None or ts > newest:
                    newest = ts
        return newest

    def _estimate_tokens(self, messages: list[dict[str, Any]]) -> int:
        rough = _rough_messages_tokens(messages)
        last_real = self.last_prompt_tokens if self.last_prompt_tokens > 0 else 0
        return max(last_real, rough)

    def _evaluate_idle_preflight(self, messages: list[dict[str, Any]]) -> IdleDecision:
        ttl_s, ttl_source = self._resolved_ttl()
        effective_s = ttl_s + self.config.grace_seconds

        def _skip(reason: str, *, gap: float = 0.0, tokens: int = 0) -> IdleDecision:
            return IdleDecision(
                should_compact=False,
                reason=reason,
                idle_seconds=gap,
                ttl_seconds=ttl_s,
                ttl_source=ttl_source,
                effective_threshold_seconds=effective_s,
                estimated_tokens=tokens,
            )

        if not self.config.enabled:
            return _skip("disabled")
        if self._is_machine_paced():
            return _skip("machine_paced")
        if self.awaiting_real_usage_after_compression:
            return _skip("awaiting_real_usage")
        if self.get_active_compression_failure_cooldown():
            return _skip("cooldown_active")

        incoming_idx = _find_incoming_user_index(messages)
        if incoming_idx is None or incoming_idx <= 0:
            return _skip("no_incoming_user_turn")
        if _has_pending_tool_calls(messages, incoming_idx):
            return _skip("pending_tool_calls")

        ref_ts = self._find_reference_timestamp(messages, incoming_idx)
        if ref_ts is None:
            return _skip("no_reference_timestamp")

        now_ts = float(self._clock())
        idle_gap = max(0.0, now_ts - ref_ts)
        stretch_key = (round(ref_ts, 3), len(messages))
        if self._latched_stretch == stretch_key:
            return _skip("already_evaluated_stretch", gap=idle_gap)

        tokens = self._estimate_tokens(messages)
        fresh_threshold = self.config.fresh_reset_after_seconds
        wants_fresh_reset = fresh_threshold > 0 and idle_gap >= fresh_threshold

        if not wants_fresh_reset and idle_gap < effective_s:
            return _skip("below_ttl", gap=idle_gap, tokens=tokens)
        if tokens < self.config.min_tokens:
            return _skip("below_min_tokens", gap=idle_gap, tokens=tokens)

        prev_rough = self.last_compression_rough_tokens
        if prev_rough > 0 and tokens < prev_rough + self.config.min_growth_tokens:
            return _skip("insufficient_growth", gap=idle_gap, tokens=tokens)

        if not wants_fresh_reset:
            has_content_fn = getattr(self._compressor, "has_content_to_compress", None)
            if callable(has_content_fn):
                try:
                    if not bool(has_content_fn(messages)):
                        return _skip("no_compressible_window", gap=idle_gap, tokens=tokens)
                except Exception:
                    pass

        return IdleDecision(
            should_compact=True,
            reason="fresh_reset_due" if wants_fresh_reset else "cache_ttl_expired",
            idle_seconds=idle_gap,
            ttl_seconds=ttl_s,
            ttl_source=ttl_source,
            effective_threshold_seconds=fresh_threshold if wants_fresh_reset else effective_s,
            estimated_tokens=tokens,
            stretch_key=stretch_key,
            fresh_reset=wants_fresh_reset,
        )

    def should_compress_preflight(self, messages: list[dict[str, Any]]) -> bool:
        """Return True when returning past cache TTL with enough context to compact."""
        try:
            with self._lock:
                decision = self._evaluate_idle_preflight(messages)
                self._last_decision = decision
                self._pending_decision = decision if decision.should_compact else None
                return decision.should_compact
        except Exception as exc:
            logger.warning("idle-compact should_compress_preflight failed; failing open: %s", exc)
            return False

    def _build_fresh_handoff_messages(
        self, messages: list[dict[str, Any]], decision: IdleDecision
    ) -> Optional[list[dict[str, Any]]]:
        incoming_idx = _find_incoming_user_index(messages)
        if incoming_idx is None or incoming_idx <= 0:
            return None
        result: list[dict[str, Any]] = []
        if isinstance(messages[0], Mapping) and messages[0].get("role") == "system":
            result.append(_clean_copy(messages[0]))
        gap_m = int(round(decision.idle_seconds / 60.0))
        handoff_msg: dict[str, Any] = {
            "role": "user",
            "content": (
                f"[IDLE COMPACTION HANDOFF]\n"
                f"Prior working context (~{decision.estimated_tokens:,} tokens) was reset after "
                f"{gap_m}m idle (TTL {decision.ttl_seconds}s via {decision.ttl_source}). "
                f"Older turns remain searchable via session_search if needed."
            ),
            "_compressed_summary": True,
        }
        result.append(handoff_msg)
        reply_idx, reply_msg = _find_last_visible_assistant_reply(messages, incoming_idx)
        incoming_copy = _clean_copy(messages[incoming_idx])
        if reply_msg is not None and reply_idx is not None:
            reply_copy = _clean_copy(reply_msg)
            if reply_idx == incoming_idx - 1:
                reply_copy["_compaction_tail"] = True
                incoming_copy["_compaction_tail"] = True
            result.append(reply_copy)
        result.append(incoming_copy)
        if _rough_messages_tokens(result) >= _rough_messages_tokens(messages):
            return None
        return result

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        """Compact ``messages``: optional long-idle reset when configured, else ContextCompressor."""
        with self._lock:
            pending = self._pending_decision
            self._pending_decision = None
            if pending is not None and pending.stretch_key is not None:
                self._latched_stretch = pending.stretch_key

        before_tokens = _rough_messages_tokens(messages)
        if (
            pending is not None
            and pending.fresh_reset
            and not force
            and not focus_topic
        ):
            try:
                candidate = self._build_fresh_handoff_messages(messages, pending)
                if candidate is not None:
                    after_tokens = _rough_messages_tokens(candidate)
                    with self._lock:
                        self.idle_compactions += 1
                        self.fresh_resets += 1
                        self.estimated_tokens_saved += max(0, before_tokens - after_tokens)
                    return candidate
            except Exception as exc:
                logger.warning("idle-compact fresh reset failed; falling back to summary: %s", exc)

        result = self._compressor.compress(
            messages,
            current_tokens=current_tokens,
            focus_topic=focus_topic,
            force=force,
            memory_context=memory_context,
            bypass_cooldown=bypass_cooldown,
        )
        self._sync_from_compressor()

        made_progress = bool(getattr(self._compressor, "_last_compression_made_progress", False))
        if not made_progress and result is not messages and len(result) < len(messages):
            made_progress = True

        if pending is not None and made_progress:
            after_tokens = _rough_messages_tokens(result)
            with self._lock:
                self.idle_compactions += 1
                self.estimated_tokens_saved += max(0, before_tokens - after_tokens)
        return result

    def get_status(self) -> dict[str, Any]:
        status: dict[str, Any]
        try:
            status = dict(self._compressor.get_status())
        except Exception:
            status = super().get_status()
        with self._lock:
            ttl_s, ttl_source = self._resolved_ttl()
            status.update(
                {
                    "engine": self.name,
                    "enabled": self.config.enabled,
                    "provider": self._provider or "default",
                    "model": self._model or "unknown",
                    "resolved_ttl_seconds": ttl_s,
                    "ttl_source": ttl_source,
                    "grace_seconds": self.config.grace_seconds,
                    "min_tokens": self.config.min_tokens,
                    "min_growth_tokens": self.config.min_growth_tokens,
                    "fresh_reset_after_seconds": self.config.fresh_reset_after_seconds,
                    "idle_compactions": self.idle_compactions,
                    "fresh_resets": self.fresh_resets,
                    "estimated_tokens_saved": self.estimated_tokens_saved,
                }
            )
            if self._last_decision is not None:
                status["last_decision"] = self._last_decision.reason
                status["last_idle_seconds"] = round(self._last_decision.idle_seconds, 1)
        return status

    def clone_for_agent(self) -> "IdleCompactEngine":
        """Build an isolated per-agent copy sharing config without mutable session state."""
        try:
            inner_clone = _build_default_compressor(
                model=self._model or str(getattr(self._compressor, "model", "") or ""),
                context_length=self.context_length,
                hermes_cfg=self._hermes_cfg,
            )
            if hasattr(inner_clone, "model_thresholds"):
                inner_clone.model_thresholds = dict(self.model_thresholds)
        except Exception:
            inner_clone = self._compressor.clone_for_agent()

        clone = IdleCompactEngine(
            config=self.config,
            compressor=inner_clone,
            hermes_cfg=self._hermes_cfg,
            clock=self._clock,
            context_length=self.context_length,
            model=self._model,
            provider=self._provider,
        )
        clone.model_thresholds = dict(self.model_thresholds)
        return clone
