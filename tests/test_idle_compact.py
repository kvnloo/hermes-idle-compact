"""Tests for the idle-compact Hermes context engine plugin."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
HERMES_ROOT = Path("/Users/kvn/.hermes/hermes-agent")
if HERMES_ROOT.is_dir() and str(HERMES_ROOT) not in sys.path:
    sys.path.insert(0, str(HERMES_ROOT))


def _load_plugin_pkg() -> Any:
    pkg_name = "idle_compact"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


pkg = _load_plugin_pkg()
IdleCompactConfig = pkg.IdleCompactConfig
IdleCompactEngine = pkg.IdleCompactEngine
resolve_cache_ttl_seconds = pkg.resolve_cache_ttl_seconds


class _StubCompressor:
    """Deterministic double mimicking ContextCompressor for unit tests."""

    def __init__(self, *, threshold_tokens: int = 140_000, context_length: int = 200_000) -> None:
        self.model = "claude-opus-5-5"
        self.threshold_tokens = threshold_tokens
        self.threshold_percent = 0.50
        self.context_length = context_length
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.last_real_prompt_tokens = 0
        self.compression_count = 0
        self.awaiting_real_usage_after_compression = False
        self.last_compression_rough_tokens = 0
        self.summary_target_ratio = 0.20
        self.tail_mode = "lean"
        self.tail_token_budget = 16_000
        self.protect_first_n = 3
        self.protect_last_n = 20
        self.model_thresholds: dict[str, float] = {}
        self.cooldown: Any = None
        self.compress_calls: list[dict[str, Any]] = []
        self._last_compression_made_progress = False
        self._has_content = True

    def _is_context_summary_message(self, msg: Any) -> bool:
        return isinstance(msg, dict) and bool(msg.get("_compressed_summary"))

    def get_active_compression_failure_cooldown(self) -> Any:
        return self.cooldown

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        return self._has_content and len(messages) >= 5

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
    ) -> None:
        self.model = model
        self.context_length = context_length

    def update_from_response(self, usage: dict[str, Any]) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        self.last_total_tokens = int(
            usage.get("total_tokens", self.last_prompt_tokens + self.last_completion_tokens)
        )
        if self.last_prompt_tokens > 0:
            self.last_real_prompt_tokens = self.last_prompt_tokens
        self.awaiting_real_usage_after_compression = False

    def should_compress(self, prompt_tokens: Optional[int] = None) -> bool:
        tok = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
        return tok >= self.threshold_tokens

    def should_compress_info(self, prompt_tokens: Optional[int] = None) -> tuple[bool, Optional[str]]:
        return self.should_compress(prompt_tokens), None

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        return False

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: Optional[int] = None,
        focus_topic: Optional[str] = None,
        force: bool = False,
        memory_context: str = "",
        bypass_cooldown: bool = False,
    ) -> list[dict[str, Any]]:
        self.compress_calls.append(
            {
                "len": len(messages),
                "current_tokens": current_tokens,
                "focus_topic": focus_topic,
                "force": force,
            }
        )
        self.compression_count += 1
        self._last_compression_made_progress = True
        self.last_compression_rough_tokens = 6_000
        return [
            messages[0],
            {"role": "user", "content": "[CONTEXT SUMMARY]: condensed", "_compressed_summary": True},
            messages[-1],
        ]

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        pass

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        pass

    def on_session_reset(self) -> None:
        self.last_prompt_tokens = 0
        self.compression_count = 0

    def get_status(self) -> dict[str, Any]:
        return {
            "last_prompt_tokens": max(self.last_prompt_tokens, 0),
            "threshold_tokens": self.threshold_tokens,
            "context_length": self.context_length,
            "compression_count": self.compression_count,
        }

    def clone_for_agent(self) -> "_StubCompressor":
        return _StubCompressor(
            threshold_tokens=self.threshold_tokens,
            context_length=self.context_length,
        )


def _sample_messages(prior_ts: float, now_ts: float, *, body_chars: int = 8_000) -> list[dict[str, Any]]:
    filler = "x" * body_chars
    return [
        {"role": "system", "content": "sys", "timestamp": prior_ts - 60},
        {"role": "user", "content": "turn 1 " + filler, "timestamp": prior_ts - 50},
        {"role": "assistant", "content": "reply 1 " + filler, "timestamp": prior_ts - 40},
        {"role": "user", "content": "turn 2 " + filler, "timestamp": prior_ts - 30},
        {"role": "assistant", "content": "reply 2 " + filler, "timestamp": prior_ts - 20},
        {"role": "user", "content": "turn 3 " + filler, "timestamp": prior_ts - 10},
        {"role": "assistant", "content": "reply 3 " + filler, "timestamp": prior_ts},
        {"role": "user", "content": "follow up", "timestamp": now_ts},
    ]


class IdleCompactTests(unittest.TestCase):
    def test_ttl_precedence_and_provider_defaults(self) -> None:
        cfg = IdleCompactConfig.from_mapping(
            {
                "ttl_by_provider": {"custom-prov": "10m"},
                "ttl_by_model": {"gemini-4-neon": 240},
            }
        )
        # 1. Model table wins over provider table & observed
        ttl, src = resolve_cache_ttl_seconds(
            provider="custom-prov", model="gemini-4-neon", cfg=cfg, observed_ttl_seconds=3600
        )
        self.assertEqual((ttl, src), (240, "config.ttl_by_model"))

        # 2. Explicit idle_seconds overrides all
        cfg_override = IdleCompactConfig.from_mapping({"idle_seconds": "7m"})
        ttl, src = resolve_cache_ttl_seconds(
            provider="claude-subscription-directsdk-experimental", model="claude-opus-5-5", cfg=cfg_override
        )
        self.assertEqual((ttl, src), (420, "config.idle_seconds"))

        # 3. DirectSDK / Claude subscription defaults to 1h even when prompt_caching says 5m
        ttl, src = resolve_cache_ttl_seconds(
            provider="claude-subscription-directsdk-experimental",
            model="claude-opus-5-5",
            hermes_cfg={"prompt_caching": {"cache_ttl": "5m"}},
            cfg=IdleCompactConfig(),
        )
        self.assertEqual((ttl, src), (3600, "provider-default:claude-subscription-1h"))

        # 4. Observed API cache creation overrides default when provided
        ttl, src = resolve_cache_ttl_seconds(
            provider="anthropic",
            model="claude-sonnet-5-5",
            cfg=IdleCompactConfig(),
            observed_ttl_seconds=3600,
        )
        self.assertEqual((ttl, src), (3600, "observed-usage:3600s"))

        # 5. Antigravity / Gemini defaults to 5m
        ttl, src = resolve_cache_ttl_seconds(
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
            cfg=IdleCompactConfig(),
        )
        self.assertEqual((ttl, src), (300, "provider-default:5m"))

    def test_preflight_triggers_at_ttl_plus_grace_and_skips_below(self) -> None:
        now = 1_700_000_000.0
        comp = _StubCompressor()
        comp.last_prompt_tokens = 45_000
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"grace_seconds": 15, "min_tokens": 32_000}),
            compressor=comp,
            hermes_cfg={},
            clock=lambda: now,
            provider="antigravity-agy",
            model="gemini-4-neon",
        )
        engine.on_session_start("sess-1", platform="cli")

        # 310s < 300 + 15 => skip
        msgs_too_soon = _sample_messages(now - 310.0, now, body_chars=100)
        self.assertFalse(engine.should_compress_preflight(msgs_too_soon))
        self.assertEqual(engine.get_status()["last_decision"], "below_ttl")

        # 320s >= 300 + 15 and 45K >= 32K => compact!
        msgs_due = _sample_messages(now - 320.0, now, body_chars=100)
        self.assertTrue(engine.should_compress_preflight(msgs_due))
        out = engine.compress(msgs_due)
        self.assertEqual(len(out), 3)
        self.assertEqual(len(comp.compress_calls), 1)
        self.assertEqual(engine.idle_compactions, 1)

        # Re-evaluating exact same stretch does not loop
        self.assertFalse(engine.should_compress_preflight(msgs_due))
        self.assertEqual(engine.get_status()["last_decision"], "already_evaluated_stretch")

    def test_guards_min_tokens_growth_tools_cooldown_and_machine_paced(self) -> None:
        now = 1_700_000_500.0
        comp = _StubCompressor()
        comp.last_prompt_tokens = 12_000
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"min_tokens": 32_000, "min_growth_tokens": 16_000}),
            compressor=comp,
            hermes_cfg={},
            clock=lambda: now,
            provider="openrouter",
            model="qwen3",
        )
        msgs = _sample_messages(now - 600.0, now, body_chars=20)
        self.assertFalse(engine.should_compress_preflight(msgs))
        self.assertEqual(engine.get_status()["last_decision"], "below_min_tokens")

        # Above min_tokens, but insufficient growth since previous compaction
        comp.last_prompt_tokens = 42_000
        comp.last_compression_rough_tokens = 35_000  # needs 35k + 16k = 51k
        self.assertFalse(engine.should_compress_preflight(msgs))
        self.assertEqual(engine.get_status()["last_decision"], "insufficient_growth")

        # Pending tool call blocks idle compaction
        comp.last_compression_rough_tokens = 0
        msgs_pending = list(msgs[:-1]) + [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "tc_1"}], "timestamp": now - 600},
            {"role": "user", "content": "ping", "timestamp": now},
        ]
        self.assertFalse(engine.should_compress_preflight(msgs_pending))
        self.assertEqual(engine.get_status()["last_decision"], "pending_tool_calls")

        # Active failure cooldown blocks
        comp.cooldown = {"remaining_seconds": 120}
        self.assertFalse(engine.should_compress_preflight(msgs))
        self.assertEqual(engine.get_status()["last_decision"], "cooldown_active")
        comp.cooldown = None

        # Machine-paced session (cron) skips
        engine.on_session_start("sess-cron", source="cron")
        self.assertFalse(engine.should_compress_preflight(msgs))
        self.assertEqual(engine.get_status()["last_decision"], "machine_paced")

    def test_observed_1h_usage_protects_claude_session_until_3615s(self) -> None:
        now = 1_700_004_000.0
        comp = _StubCompressor()
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"grace_seconds": 15, "min_tokens": 32_000}),
            compressor=comp,
            hermes_cfg={},
            clock=lambda: now,
            provider="anthropic",
            model="claude-sonnet-5-5",
        )
        engine.update_from_response(
            {
                "prompt_tokens": 90_000,
                "completion_tokens": 200,
                "cache_creation": {"ephemeral_1h_input_tokens": 50_000},
            }
        )
        msgs_20m = _sample_messages(now - 1200.0, now, body_chars=100)
        self.assertFalse(engine.should_compress_preflight(msgs_20m))
        self.assertEqual(engine.get_status()["resolved_ttl_seconds"], 3600)

        msgs_61m = _sample_messages(now - 3660.0, now, body_chars=100)
        self.assertTrue(engine.should_compress_preflight(msgs_61m))

    def test_optional_fresh_reset_threshold(self) -> None:
        now = 1_700_010_000.0
        comp = _StubCompressor()
        comp.last_prompt_tokens = 60_000
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping(
                {"min_tokens": 32_000, "fresh_reset_after_seconds": "2h"}
            ),
            compressor=comp,
            hermes_cfg={},
            clock=lambda: now,
            provider="antigravity-agy",
        )
        msgs = _sample_messages(now - 9_000.0, now, body_chars=2_000)
        self.assertTrue(engine.should_compress_preflight(msgs))
        out = engine.compress(msgs)
        self.assertEqual(len(comp.compress_calls), 0)
        self.assertEqual(engine.fresh_resets, 1)
        self.assertIn("[IDLE COMPACTION HANDOFF]", out[1]["content"])
        self.assertEqual(out[-1]["content"], "follow up")

    def test_real_hermes_context_compressor_forwarding_and_clone(self) -> None:
        if not HERMES_ROOT.is_dir():
            self.skipTest("Hermes agent source tree not available")
        engine = IdleCompactEngine(
            hermes_cfg={"compression": {"threshold": 0.50, "protect_last_n": 10}},
            provider="claude-subscription-directsdk-experimental",
            model="claude-opus-5-5",
        )
        engine.awaiting_real_usage_after_compression = True
        self.assertTrue(engine.awaiting_real_usage_after_compression)
        engine.awaiting_real_usage_after_compression = False
        self.assertFalse(engine.awaiting_real_usage_after_compression)
        self.assertGreater(engine.threshold_tokens, 0)
        self.assertIsNotNone(engine._is_context_summary_message)
        clone = engine.clone_for_agent()
        self.assertIsNot(clone, engine)
        self.assertIsNot(clone._compressor, engine._compressor)
        clone.update_model("gemini-4-neon", 1_048_576, provider="antigravity-agy")
        self.assertEqual(clone.get_status()["resolved_ttl_seconds"], 300)
        self.assertEqual(engine.get_status()["resolved_ttl_seconds"], 3600)
        self.assertEqual(clone.threshold_tokens_cap, 180_000)
        self.assertEqual(clone.threshold_tokens, 180_000)

    def test_status_formatting_and_config_aliases(self) -> None:
        cfg = IdleCompactConfig.from_mapping(
            {
                "handoff_threshold_tokens_cap": "165000",
                "handoff_capsule_enabled": True,
                "tool_envelope_trim_chars": 2000,
                "handoff_capsule_max_chars": 2800,
            }
        )
        self.assertEqual(cfg.threshold_tokens_cap, 165_000)
        self.assertTrue(cfg.handoff_capsule_enabled)
        self.assertEqual(cfg.tool_envelope_trim_chars, 2000)
        self.assertEqual(cfg.handoff_capsule_max_chars, 2800)

        comp = _StubCompressor(threshold_tokens=500_000, context_length=1_000_000)
        engine = IdleCompactEngine(config=cfg, compressor=comp, hermes_cfg={}, provider="antigravity-agy")
        status = engine.get_status()
        self.assertEqual(status["threshold_tokens_cap"], 165_000)
        self.assertEqual(status["threshold_tokens"], 165_000)
        self.assertEqual(status["capsules_emitted"], 0)
        self.assertEqual(status["tool_chars_trimmed"], 0)
        rendered = pkg.format_idle_compact_status(status)
        self.assertIn("threshold_cap=165,000", rendered)
        self.assertIn("capsules=0", rendered)
        self.assertIn("tool_chars_trimmed=0", rendered)


if __name__ == "__main__":
    unittest.main()
