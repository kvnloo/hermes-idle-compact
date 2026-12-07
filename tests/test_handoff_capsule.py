"""Tests for VD-09 handoff capsule, JSON tool-envelope trimmer, and live threshold_tokens_cap."""

from __future__ import annotations

import importlib.util
import json
import math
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
CAPSULE_BEGIN = pkg.CAPSULE_BEGIN
CAPSULE_END = pkg.CAPSULE_END
HandoffCapsule = pkg.HandoffCapsule
IdleCompactConfig = pkg.IdleCompactConfig
IdleCompactEngine = pkg.IdleCompactEngine
coerce_threshold_tokens_cap = pkg.coerce_threshold_tokens_cap
extract_handoff_capsule = pkg.extract_handoff_capsule
parse_handoff_capsule = pkg.parse_handoff_capsule
redact_secrets = pkg.redact_secrets
render_handoff_capsule = pkg.render_handoff_capsule
strip_handoff_capsules = pkg.strip_handoff_capsules
trim_tool_envelope = pkg.trim_tool_envelope
trim_tool_envelopes_in_messages = pkg.trim_tool_envelopes_in_messages
SUMMARY_END_MARKER = pkg.capsule.SUMMARY_END_MARKER


class _ForgetfulCompressor:
    """Stub compressor that drops all prior detail on every compaction (worst-case LLM summarizer)."""

    def __init__(
        self,
        *,
        threshold_tokens: int = 500_000,
        threshold_percent: float = 0.50,
        context_length: int = 1_000_000,
        use_end_marker: bool = True,
    ) -> None:
        self.model = "gemini-pro-orchestrator-neon"
        self.threshold_tokens = threshold_tokens
        self.threshold_percent = threshold_percent
        self.context_length = context_length
        self.threshold_tokens_cap: Optional[int] = None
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
        self.proactive_prune_tokens = 0
        self.proactive_prune_min_result_chars = 8000
        self.proactive_prune_min_reclaim_tokens = 4096
        self.min_tail_user_messages = 1
        self.model_thresholds: dict[str, float] = {}
        self._last_compression_made_progress = False
        self._use_end_marker = use_end_marker
        self.seen_inputs: list[list[dict[str, Any]]] = []

    def _is_context_summary_message(self, msg: Any) -> bool:
        return isinstance(msg, dict) and bool(msg.get("_compressed_summary"))

    def get_active_compression_failure_cooldown(self) -> Any:
        return None

    def has_content_to_compress(self, messages: list[dict[str, Any]]) -> bool:
        return len(messages) >= 5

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
        self.seen_inputs.append(list(messages))
        self.compression_count += 1
        self._last_compression_made_progress = True
        self.last_compression_rough_tokens = 2_000
        body = f"[CONTEXT COMPACTION — REFERENCE ONLY] Generic lossy summary round {self.compression_count}."
        if self._use_end_marker:
            body = f"{body}\n\n{SUMMARY_END_MARKER}"
        summary_msg = {
            "role": "user",
            "content": body,
            "_compressed_summary": True,
        }
        head = [messages[0]] if messages and messages[0].get("role") == "system" else []
        tail = messages[-2:] if len(messages) >= 4 else messages[-1:]
        return head + [summary_msg] + tail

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

    def clone_for_agent(self) -> "_ForgetfulCompressor":
        return _ForgetfulCompressor(
            threshold_tokens=self.threshold_tokens,
            threshold_percent=self.threshold_percent,
            context_length=self.context_length,
            use_end_marker=self._use_end_marker,
        )


class LiveCompressionCapTests(unittest.TestCase):
    def test_coerce_threshold_tokens_cap_semantics(self) -> None:
        self.assertEqual(IdleCompactEngine._coerce_threshold_tokens_cap(180_000), 180_000)
        self.assertEqual(IdleCompactEngine._coerce_threshold_tokens_cap(180_000.0), 180_000)
        self.assertEqual(IdleCompactEngine._coerce_threshold_tokens_cap("180000"), 180_000)
        self.assertEqual(IdleCompactEngine._coerce_threshold_tokens_cap(" 180_000 "), 180_000)
        self.assertEqual(IdleCompactEngine._coerce_threshold_tokens_cap("180000.0"), 180_000)
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(None))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(0))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(-500))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(True))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(False))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(""))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap("not-a-number"))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(float("nan")))
        self.assertIsNone(IdleCompactEngine._coerce_threshold_tokens_cap(float("inf")))

    def test_live_config_reload_simulation_matches_session_compression_py(self) -> None:
        """Directly simulates tui_gateway/session_compression.py lines 115-177."""
        comp = _ForgetfulCompressor(threshold_tokens=500_000, context_length=1_000_000)
        cc = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"handoff_threshold_tokens_cap": 180_000}),
            compressor=comp,
            hermes_cfg={},
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )
        # Initial 180k cap clamps the 500k ratio threshold.
        self.assertEqual(cc.threshold_tokens_cap, 180_000)
        self.assertEqual(cc.threshold_tokens, 180_000)

        # Simulate live reload setting cap to 150k + updating inner compressor knobs.
        compression = {
            "tail_mode": "lean",
            "protect_last_n": 18,
            "min_tail_user_messages": 2,
            "proactive_prune_tokens": 90_000,
            "threshold_tokens": "150000",
        }
        cc.tail_mode = compression["tail_mode"]
        cc.protect_last_n = compression["protect_last_n"]
        cc.min_tail_user_messages = compression["min_tail_user_messages"]
        cc.proactive_prune_tokens = compression["proactive_prune_tokens"]
        cc.threshold_tokens_cap = cc._coerce_threshold_tokens_cap(compression.get("threshold_tokens"))
        cc._threshold_tokens = cc._tail_token_budget = None

        self.assertEqual(cc.threshold_tokens_cap, 150_000)
        self.assertEqual(comp.threshold_tokens_cap, 150_000)
        self.assertEqual(cc.threshold_tokens, 150_000)
        # Outer protect_last_n MUST stay 0 so idle preflight never gets skipped,
        # while inner compressor receives the live-reloaded value.
        self.assertEqual(cc.protect_last_n, 0)
        self.assertEqual(comp.protect_last_n, 18)
        self.assertEqual(comp.min_tail_user_messages, 2)
        self.assertEqual(comp.proactive_prune_tokens, 90_000)

        # Simulate live reload clearing threshold_tokens to None (ratio-only).
        cc.threshold_tokens_cap = cc._coerce_threshold_tokens_cap(None)
        cc._threshold_tokens = cc._tail_token_budget = None
        self.assertIsNone(cc.threshold_tokens_cap)
        self.assertIsNone(comp.threshold_tokens_cap)
        self.assertEqual(cc.threshold_tokens, 500_000)

    def test_real_context_compressor_live_reload_and_180k_cap(self) -> None:
        if not HERMES_ROOT.is_dir():
            self.skipTest("Hermes agent source tree not available")

        engine = IdleCompactEngine(
            hermes_cfg={"compression": {"threshold": 0.50, "protect_last_n": 12}},
            context_length=1_000_000,
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )
        # Default 180k cap applies to 1M-window model (50% would be 500k without cap).
        self.assertEqual(engine.threshold_tokens_cap, 180_000)
        self.assertEqual(engine.threshold_tokens, 180_000)

        # Exact sequence from tui_gateway/session_compression.py lines 165-176.
        engine.context_length = 1_000_000
        engine.threshold_tokens_cap = engine._coerce_threshold_tokens_cap(160_000)
        engine._threshold_tokens = engine._tail_token_budget = None
        self.assertEqual(engine.threshold_tokens_cap, 160_000)
        self.assertEqual(engine.threshold_tokens, 160_000)

        # Clear cap to None -> reverts to ratio threshold (~500k on 1M window).
        engine.threshold_tokens_cap = engine._coerce_threshold_tokens_cap(None)
        engine._threshold_tokens = engine._tail_token_budget = None
        self.assertIsNone(engine.threshold_tokens_cap)
        self.assertGreater(engine.threshold_tokens, 400_000)

        # Re-apply 180k cap and verify clone preserves it.
        engine.threshold_tokens_cap = engine._coerce_threshold_tokens_cap("180000")
        engine._threshold_tokens = engine._tail_token_budget = None
        self.assertEqual(engine.threshold_tokens, 180_000)
        clone = engine.clone_for_agent()
        self.assertEqual(clone.threshold_tokens_cap, 180_000)
        self.assertEqual(clone.threshold_tokens, 180_000)

    def test_real_hermes_session_compression_hot_reload_end_to_end(self) -> None:
        """Executes the full tui_gateway/session_compression.py (lines 118-177) sequence on real ContextCompressor."""
        if not HERMES_ROOT.is_dir():
            self.skipTest("Hermes agent source tree not available")
        from agent.context_compressor import resolve_model_threshold

        cc = IdleCompactEngine(
            hermes_cfg={"compression": {"threshold": 0.50, "protect_last_n": 12}},
            context_length=1_000_000,
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )

        # Mirror lines 118-177 of Hermes tui_gateway/session_compression.py verbatim.
        def _run_hot_reload(compression: dict[str, Any], new_ctx: Optional[int]) -> None:
            cc.tail_mode = str(compression.get("tail_mode", "lean"))
            cc.proactive_prune_tokens = int(compression.get("proactive_prune_tokens", 0))
            cc.proactive_prune_min_result_chars = int(compression.get("proactive_prune_min_result_chars", 8000))
            cc.proactive_prune_min_reclaim_tokens = int(compression.get("proactive_prune_min_reclaim_tokens", 4096))
            cc.protect_last_n = int(compression.get("protect_last_n", 20))
            cc.min_tail_user_messages = int(compression.get("min_tail_user_messages", 1))
            cc.summary_target_ratio = float(compression.get("target_ratio", 0.20))
            cc.model_thresholds = dict(compression.get("model_thresholds") or {})
            pct = float(compression.get("threshold", 0.50))
            cc._config_threshold_percent = cc._configured_threshold_percent = pct
            base = cc._base_threshold_percent = resolve_model_threshold(
                "gemini-pro-orchestrator-neon", cc.model_thresholds, pct, "antigravity-agy"
            )
            cc.threshold_percent = cc._effective_threshold_percent(cc.context_length, base)
            if new_ctx is not None:
                cc._config_context_length = new_ctx
                cc.context_length = new_ctx
            elif getattr(cc, "_config_context_length", None) is not None:
                cc._config_context_length = None
                cc._resolved_context_length = None
            cc.threshold_tokens_cap = cc._coerce_threshold_tokens_cap(
                compression.get("threshold_tokens")
            )
            cc._threshold_tokens = cc._tail_token_budget = None

        _run_hot_reload(
            {
                "threshold": 0.50,
                "threshold_tokens": 180_000,
                "protect_last_n": 16,
                "min_tail_user_messages": 2,
                "proactive_prune_tokens": 90_000,
                "tail_mode": "lean",
            },
            new_ctx=1_000_000,
        )
        self.assertEqual(cc.threshold_tokens_cap, 180_000)
        self.assertEqual(cc.threshold_tokens, 180_000)
        self.assertEqual(cc.protect_last_n, 0)
        self.assertEqual(cc._compressor.protect_last_n, 16)
        self.assertEqual(cc._compressor.min_tail_user_messages, 2)
        self.assertEqual(cc._compressor.proactive_prune_tokens, 90_000)

        # Hot-reload lowering cap to 145k.
        _run_hot_reload({"threshold": 0.50, "threshold_tokens": "145000"}, new_ctx=1_000_000)
        self.assertEqual(cc.threshold_tokens_cap, 145_000)
        self.assertEqual(cc.threshold_tokens, 145_000)

        # Hot-reload clearing threshold_tokens to None -> ratio-only (~500k on 1M window).
        _run_hot_reload({"threshold": 0.50, "threshold_tokens": None}, new_ctx=1_000_000)
        self.assertIsNone(cc.threshold_tokens_cap)
        self.assertGreater(cc.threshold_tokens, 400_000)


class HandoffCapsuleAndTrimmerTests(unittest.TestCase):
    def test_five_consecutive_compactions_preserve_turn1_ask_and_constraints(self) -> None:
        """Turn-1 verbatim ask & standing constraints survive 5 consecutive lossy compactions."""
        comp = _ForgetfulCompressor(threshold_tokens=180_000, context_length=1_000_000)
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping(
                {
                    "threshold_tokens_cap": 180_000,
                    "handoff_capsule_enabled": True,
                    "handoff_capsule_max_chars": 3_200,
                    "tool_envelope_trim_chars": 2_500,
                }
            ),
            compressor=comp,
            hermes_cfg={},
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )

        turn1_ask = (
            "Implement VD-09 180k auto-handoff capsule and fix _coerce_threshold_tokens_cap "
            "in kvnloo/hermes-idle-compact."
        )
        turn1_constraint_1 = "Never modify ~/.hermes live configs or daemons."
        turn1_constraint_2 = "Always use pure Python stdlib with zero new third-party dependencies."

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a coding assistant."},
            {
                "role": "user",
                "content": f"{turn1_ask} {turn1_constraint_1} {turn1_constraint_2}",
            },
            {
                "role": "assistant",
                "content": (
                    "Working on branch neon/handoff-capsule-and-live-cap at commit acd77ab. "
                    "We will edit capsule.py, config.py, and engine.py."
                ),
            },
            {
                "role": "tool",
                "tool_call_id": "tc_init",
                "content": json.dumps(
                    {
                        "ok": False,
                        "exit_code": 1,
                        "command": "pytest tests/test_idle_compact.py",
                        "error": "AttributeError: 'IdleCompactEngine' object has no attribute '_coerce_threshold_tokens_cap'",
                        "stdout": "x" * 12_000,
                    }
                ),
            },
            {
                "role": "assistant",
                "content": "Found the missing _coerce_threshold_tokens_cap method and reproduced it.",
            },
        ]

        for round_idx in range(1, 6):
            # Add several new turns each round so Turn 1 falls completely out of raw history.
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Round {round_idx} follow-up: tighten edge case #{round_idx} in "
                            f"tests/test_handoff_capsule.py and verify PR kvnloo/hermes-idle-compact#42."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"Round {round_idx} decision: keep anchor retention intact for round {round_idx}. "
                            + ("analysis detail " * 80)
                        ),
                    },
                    {
                        "role": "tool",
                        "tool_call_id": f"tc_r{round_idx}",
                        "content": json.dumps(
                            {
                                "ok": True,
                                "exit_code": 0,
                                "command": "pytest --rootdir=tests tests -v",
                                "path": "tests/test_handoff_capsule.py",
                                "stdout": ("log line " * 1_500) + f"\n{10 + round_idx} passed in 0.42s",
                            }
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": f"Round {round_idx} complete: {10 + round_idx} passed in 0.42s.",
                    },
                ]
            )

            messages = engine.compress(messages, current_tokens=185_000)

            # Verify exactly ONE capsule block exists per compaction (never stacked/duplicated).
            all_text = "\n".join(str(m.get("content", "")) for m in messages)
            self.assertEqual(all_text.count(CAPSULE_BEGIN), 1)
            self.assertEqual(all_text.count(CAPSULE_END), 1)

            # Verify capsule sits cleanly BEFORE SUMMARY_END_MARKER on the summary message.
            summary_msgs = [m for m in messages if m.get("_compressed_summary")]
            self.assertEqual(len(summary_msgs), 1)
            summary_content = summary_msgs[0]["content"]
            self.assertLess(summary_content.index(CAPSULE_END), summary_content.index(SUMMARY_END_MARKER))

            parsed = parse_handoff_capsule(summary_content)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertEqual(parsed.compaction_round, round_idx)

        # After 5 consecutive lossy compactions, Turn-1 ask & standing constraints are 100% preserved!
        final_capsule = parse_handoff_capsule(
            "\n".join(str(m.get("content", "")) for m in messages)
        )
        assert final_capsule is not None
        self.assertEqual(final_capsule.compaction_round, 5)
        self.assertEqual(engine.capsules_emitted, 5)
        self.assertGreater(engine.tool_chars_trimmed, 50_000)
        self.assertTrue(
            any(turn1_ask in ask for ask in final_capsule.verbatim_asks),
            f"Turn-1 verbatim ask lost after 5 compactions: {final_capsule.verbatim_asks}",
        )
        self.assertTrue(
            any("~/.hermes" in d for d in final_capsule.decisions_and_constraints),
            f"Turn-1 ~/.hermes constraint lost: {final_capsule.decisions_and_constraints}",
        )
        self.assertTrue(
            any("pure Python stdlib" in d for d in final_capsule.decisions_and_constraints),
            f"Turn-1 stdlib constraint lost: {final_capsule.decisions_and_constraints}",
        )
        self.assertTrue(
            any("neon/handoff-capsule-and-live-cap" in a for a in final_capsule.active_artifacts),
            f"Active branch lost: {final_capsule.active_artifacts}",
        )
        self.assertTrue(
            any("15 passed" in r for r in final_capsule.verification_receipts),
            f"Latest verification receipt lost: {final_capsule.verification_receipts}",
        )
        # Initial turn-1 AttributeError was superseded by passing runs -> cleared from open_blockers!
        self.assertEqual(final_capsule.open_blockers, [])

    def test_json_tool_envelope_trimmer_preserves_structural_keys_and_cuts_bloat(self) -> None:
        big_stdout = "HEADER_START_MARKER\n" + ("verbose debug trace payload line\n" * 1_200) + "TAIL_END_MARKER_42"
        payload = {
            "ok": False,
            "success": False,
            "status": "failed",
            "exit_code": 2,
            "error": "AssertionError: threshold_tokens expected 180000",
            "stderr": "Traceback (most recent call last):\n  File engine.py, line 42\nAssertionError",
            "path": "/Users/kvn/workspace/wt/neon-idle-compact-handoff/engine.py",
            "file": "engine.py",
            "command": "pytest tests/test_handoff_capsule.py",
            "url": "https://github.com/kvnloo/hermes-idle-compact",
            "pr_url": "https://github.com/kvnloo/hermes-idle-compact/pull/1",
            "stdout": big_stdout,
        }
        raw_json = json.dumps(payload)
        self.assertGreater(len(raw_json), 35_000)

        trimmed, saved = trim_tool_envelope(raw_json, max_chars=2_500)
        self.assertGreater(saved, 30_000)
        self.assertLessEqual(len(trimmed), 2_500)
        reduction_pct = saved / len(raw_json)
        self.assertGreater(reduction_pct, 0.90)

        # Must remain valid JSON with every structural key preserved!
        parsed = json.loads(trimmed)
        self.assertIs(parsed["ok"], False)
        self.assertIs(parsed["success"], False)
        self.assertEqual(parsed["status"], "failed")
        self.assertEqual(parsed["exit_code"], 2)
        self.assertEqual(parsed["error"], payload["error"])
        self.assertEqual(parsed["path"], payload["path"])
        self.assertEqual(parsed["file"], payload["file"])
        self.assertEqual(parsed["command"], payload["command"])
        self.assertEqual(parsed["url"], payload["url"])
        self.assertEqual(parsed["pr_url"], payload["pr_url"])
        self.assertIn("HEADER_START_MARKER", parsed["stdout"])
        self.assertIn("TAIL_END_MARKER_42", parsed["stdout"])
        self.assertRegex(parsed["stdout"], r"\[trimmed \d+ chars\]")

        # Small payloads are untouched.
        small = json.dumps({"ok": True, "exit_code": 0, "stdout": "ok"})
        small_out, small_saved = trim_tool_envelope(small, max_chars=2_500)
        self.assertEqual(small_out, small)
        self.assertEqual(small_saved, 0)

        # Non-JSON oversized stdout keeps head+tail + exact [trimmed N chars] marker.
        raw_text = "START_RAW\n" + ("A" * 20_000) + "\nEND_RAW"
        raw_trimmed, raw_saved = trim_tool_envelope(raw_text, max_chars=2_000)
        self.assertLessEqual(len(raw_trimmed), 2_000)
        self.assertGreater(raw_saved / len(raw_text), 0.85)
        self.assertIn("START_RAW", raw_trimmed)
        self.assertIn("END_RAW", raw_trimmed)
        self.assertRegex(raw_trimmed, r"\[trimmed \d+ chars\]")

        # trim_tool_envelopes_in_messages only trims role="tool" and never mutates caller dicts.
        msgs = [
            {"role": "user", "content": "U" * 10_000},
            {"role": "tool", "tool_call_id": "t1", "content": raw_json},
            {"role": "assistant", "content": "A" * 10_000},
        ]
        out_msgs, n_trimmed, chars_trimmed = trim_tool_envelopes_in_messages(msgs, max_chars=2_500)
        self.assertEqual(n_trimmed, 1)
        self.assertEqual(chars_trimmed, saved)
        self.assertEqual(len(out_msgs[0]["content"]), 10_000)
        self.assertEqual(len(out_msgs[2]["content"]), 10_000)
        self.assertEqual(len(msgs[1]["content"]), len(raw_json))  # original dict unmutated

    def test_secret_redaction_inside_capsules_without_false_positives(self) -> None:
        secrets = [
            "sk-ant-api03-SuperSecretAnthropicKey9876543210",
            "sk-proj-OpenAISecretKeyValue1234567890abcd",
            "ghp_0123456789abcdefghijklmnopqrstuvwxyzABCD",
            "github_pat_11ABCDEFG_0123456789abcdefghijklmno",
            "AIzaSyDummyGoogleApiKey1234567890abcdefg",
            "AKIAIOSFODNN7EXAMPLE",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyMTIzIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
            "SuperSecretDbPass99",
            "MyCustomTokenSecretXYZ",
        ]
        messages = [
            {
                "role": "user",
                "content": (
                    f"Never leak {secrets[0]} or {secrets[1]} or {secrets[2]} or {secrets[3]}. "
                    f"Always keep threshold_tokens=180000 and min_tokens: 32000 intact. "
                    f"Do not log https://admin:{secrets[7]}@db.internal/prod or "
                    f"Authorization: Bearer {secrets[6]}."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"Rule: scrub API_KEY={secrets[8]}, Google key {secrets[4]}, AWS {secrets[5]}, "
                    "and PEM keys:\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecret\n"
                    "-----END RSA PRIVATE KEY-----\nWorking on commit acd77ab."
                ),
            },
        ]
        capsule = extract_handoff_capsule(messages)
        rendered = render_handoff_capsule(capsule)

        for secret in secrets:
            self.assertNotIn(secret, rendered, f"Secret leaked into capsule: {secret}")
        self.assertNotIn("MIIEpAIBAAKCAQEAsecret", rendered)
        self.assertIn("[REDACTED]", rendered)
        # Non-secret config values and commit SHA must survive untouched!
        self.assertIn("threshold_tokens=180000", rendered)
        self.assertIn("min_tokens: 32000", rendered)
        self.assertIn("acd77ab", rendered)

    def test_180k_mid_turn_threshold_triggers_capsule_and_trimming_without_idle_gap(self) -> None:
        comp = _ForgetfulCompressor(threshold_tokens=500_000, context_length=1_000_000)
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"threshold_tokens_cap": 180_000}),
            compressor=comp,
            hermes_cfg={},
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )
        self.assertEqual(engine.threshold_tokens, 180_000)
        self.assertFalse(engine.should_compress(150_000))
        self.assertTrue(engine.should_compress(185_000))

        big_tool_json = json.dumps(
            {
                "ok": True,
                "exit_code": 0,
                "command": "pytest -q",
                "path": "engine.py",
                "stdout": ("diagnostic row\n" * 2_000) + "\n24 passed in 0.55s",
            }
        )
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix 180k mid-turn compaction and always preserve constraints."},
            {"role": "assistant", "content": "Running test suite on branch neon/handoff-capsule-and-live-cap."},
            {"role": "tool", "tool_call_id": "tc1", "content": big_tool_json},
            {"role": "assistant", "content": "Tests passed: 24 passed in 0.55s."},
            {"role": "user", "content": "Continue with the benchmark next."},
        ]

        out = engine.compress(msgs, current_tokens=185_000)
        # Delegate received trimmed tool payload BEFORE summarizing!
        self.assertEqual(len(comp.seen_inputs), 1)
        delegate_tool_msg = comp.seen_inputs[0][3]
        self.assertLessEqual(len(delegate_tool_msg["content"]), 2_500)
        self.assertEqual(json.loads(delegate_tool_msg["content"])["exit_code"], 0)

        # Output carries deterministic capsule, updates new metrics, and does NOT miscount idle_compactions.
        self.assertEqual(engine.capsules_emitted, 1)
        self.assertGreater(engine.tool_chars_trimmed, 25_000)
        self.assertEqual(engine.idle_compactions, 0)

        parsed = parse_handoff_capsule("\n".join(str(m.get("content", "")) for m in out))
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertTrue(any("180k mid-turn compaction" in a for a in parsed.verbatim_asks))
        self.assertTrue(any("24 passed" in r for r in parsed.verification_receipts))

    def test_open_blocker_preserved_when_unresolved(self) -> None:
        msgs = [
            {"role": "user", "content": "Run full test suite and report any failures."},
            {
                "role": "tool",
                "tool_call_id": "tc_fail",
                "content": json.dumps(
                    {
                        "ok": False,
                        "exit_code": 1,
                        "command": "pytest tests/test_idle_compact.py",
                        "error": "AssertionError: expected 180000 got 500000",
                    }
                ),
            },
            {"role": "user", "content": "BLOCKER: waiting on schema migration before retry."},
        ]
        capsule = extract_handoff_capsule(msgs)
        self.assertGreaterEqual(len(capsule.open_blockers), 1)
        self.assertTrue(any("AssertionError" in b for b in capsule.open_blockers))
        self.assertTrue(any("schema migration" in b for b in capsule.open_blockers))

    def test_opt_out_toggles_disable_capsule_and_trimming(self) -> None:
        comp = _ForgetfulCompressor(threshold_tokens=500_000, context_length=1_000_000)
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping(
                {
                    "threshold_tokens_cap": None,
                    "handoff_capsule_enabled": False,
                    "tool_envelope_trim_chars": 0,
                }
            ),
            compressor=comp,
            hermes_cfg={},
        )
        self.assertIsNone(engine.threshold_tokens_cap)
        self.assertEqual(engine.threshold_tokens, 500_000)

        big_tool = json.dumps({"ok": True, "stdout": "Z" * 10_000})
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Always preserve this constraint."},
            {"role": "tool", "tool_call_id": "t1", "content": big_tool},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "next"},
        ]
        out = engine.compress(msgs)
        self.assertEqual(len(comp.seen_inputs[0][2]["content"]), len(big_tool))
        self.assertEqual(engine.capsules_emitted, 0)
        self.assertEqual(engine.tool_chars_trimmed, 0)
        self.assertNotIn(CAPSULE_BEGIN, "\n".join(str(m.get("content", "")) for m in out))

    def test_capsule_round_trip_and_strict_max_chars_cap(self) -> None:
        cap = HandoffCapsule(
            verbatim_asks=[f"Original ask #{i}: " + ("important phrasing " * 15) for i in range(6)],
            decisions_and_constraints=[f"Never violate rule #{i}: " + ("constraint detail " * 12) for i in range(8)],
            active_artifacts=[f"file: src/module_{i}.py" for i in range(12)],
            open_blockers=[f"RuntimeError: blocker {i}" for i in range(5)],
            verification_receipts=[f"pytest: {i * 10} passed in 0.5s" for i in range(1, 5)],
            compaction_round=4,
        )
        rendered = render_handoff_capsule(cap, max_chars=1_200)
        self.assertLessEqual(len(rendered), 1_200)
        self.assertTrue(rendered.startswith(CAPSULE_BEGIN))
        self.assertTrue(rendered.endswith(CAPSULE_END))

        parsed = parse_handoff_capsule(rendered)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.compaction_round, 4)
        # Anchor ask #0 must survive tight budget!
        self.assertTrue(any("Original ask #0" in a for a in parsed.verbatim_asks))
        self.assertTrue(any("Never violate rule #0" in d for d in parsed.decisions_and_constraints))

        # strip_handoff_capsules cleanly removes block leaving surrounding text intact.
        wrapped = f"Before text.\n\n{rendered}\n\nAfter text."
        stripped = strip_handoff_capsules(wrapped)
        self.assertNotIn(CAPSULE_BEGIN, stripped)
        self.assertIn("Before text.", stripped)
        self.assertIn("After text.", stripped)

    def test_merged_summary_carrier_preserves_live_user_turn_and_replaces_old_capsule(self) -> None:
        old_capsule = render_handoff_capsule(
            HandoffCapsule(
                verbatim_asks=["Build VD-09 handoff capsule with zero LLM calls."],
                decisions_and_constraints=["Never touch ~/.hermes live configs."],
                active_artifacts=["branch: neon/handoff-capsule-and-live-cap"],
                compaction_round=1,
            )
        )
        merged_carrier = {
            "role": "user",
            "content": (
                f"[CONTEXT COMPACTION — REFERENCE ONLY] Older summary.\n\n"
                f"{old_capsule}\n\n"
                f"{SUMMARY_END_MARKER}\n\n"
                f"Now add live reload tests for session_compression.py."
            ),
            "_compressed_summary": True,
        }
        capsule = extract_handoff_capsule([merged_carrier])
        self.assertEqual(capsule.compaction_round, 2)
        self.assertIn("Build VD-09 handoff capsule with zero LLM calls.", capsule.verbatim_asks)
        self.assertIn("Now add live reload tests for session_compression.py.", capsule.verbatim_asks)
        # Summary scaffold must NEVER be extracted as a user ask.
        self.assertFalse(any("CONTEXT COMPACTION" in a for a in capsule.verbatim_asks))

    def test_synthetic_200k_token_60_turn_session_retention_and_trimming(self) -> None:
        from idle_compact.engine import _rough_messages_tokens

        comp = _ForgetfulCompressor(threshold_tokens=500_000, context_length=1_000_000)
        engine = IdleCompactEngine(
            config=IdleCompactConfig.from_mapping({"threshold_tokens_cap": 180_000}),
            compressor=comp,
            hermes_cfg={},
            provider="antigravity-agy",
            model="gemini-pro-orchestrator-neon",
        )

        turn1_ask = (
            "Implement VD-09 180k auto-handoff capsule and fix _coerce_threshold_tokens_cap "
            "in kvnloo/hermes-idle-compact."
        )
        constraints = [
            "Never modify ~/.hermes live configs or daemons.",
            "Always use pure Python stdlib only with zero new third-party dependencies.",
            "Preserve 100% backwards compatibility with existing IdleCompactEngine tests.",
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a senior coding assistant."},
            {"role": "user", "content": f"{turn1_ask} {' '.join(constraints)}"},
            {
                "role": "assistant",
                "content": (
                    "Working on branch neon/handoff-capsule-and-live-cap from commit acd77ab. "
                    "Editing capsule.py, config.py, and engine.py."
                ),
            },
        ]
        for turn in range(1, 61):
            tool_json = json.dumps(
                {
                    "ok": turn % 12 != 0,
                    "exit_code": 0 if turn % 12 != 0 else 1,
                    "status": "ok" if turn % 12 != 0 else "failed",
                    "command": f"pytest tests/test_handoff_capsule.py -k turn_{turn}",
                    "path": "tests/test_handoff_capsule.py",
                    "pr_url": "https://github.com/kvnloo/hermes-idle-compact/pull/1",
                    "error": "" if turn % 12 != 0 else f"AssertionError: synthetic failure at turn {turn}",
                    "stdout": f"TURN_{turn}_START\n"
                    + (f"trace_line_turn_{turn}_payload_abcdef0123456789\n" * 290)
                    + (
                        f"19 passed in 0.48s\nTURN_{turn}_END"
                        if turn % 12 != 0
                        else f"1 failed at turn {turn}\nTURN_{turn}_END"
                    ),
                }
            )
            if turn % 15 == 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Checkpoint {turn}: verify trimming and never leak "
                            "sk-ant-api03-benchsecret9876543210."
                        ),
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Turn {turn}: inspected engine.py and ran tests.",
                    "tool_calls": [
                        {
                            "id": f"tc_{turn}",
                            "type": "function",
                            "function": {
                                "name": "terminal",
                                "arguments": json.dumps(
                                    {"command": f"pytest -k turn_{turn}", "path": "engine.py"}
                                ),
                            },
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"tc_{turn}", "content": tool_json})
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Turn {turn} complete (19 passed in 0.48s)."
                        if turn % 12 != 0
                        else f"Turn {turn}: reproduced failure, fixing next."
                    ),
                }
            )

        before_tokens = _rough_messages_tokens(messages)
        self.assertGreaterEqual(before_tokens, 200_000)
        self.assertTrue(engine.should_compress(before_tokens))

        compacted = engine.compress(messages, current_tokens=before_tokens)
        summarizer_in_tokens = _rough_messages_tokens(comp.seen_inputs[0])
        after_tokens = _rough_messages_tokens(compacted)

        # Pre-summarizer trimming alone cuts >75% of input tokens; full compaction cuts >95%.
        self.assertGreater(1.0 - summarizer_in_tokens / before_tokens, 0.75)
        self.assertGreater(1.0 - after_tokens / before_tokens, 0.95)
        self.assertGreater(engine.tool_chars_trimmed, 600_000)

        # Verify 100% retention of Turn-1 ask, all 3 standing constraints, branch, commit & PR!
        final_text = "\n".join(str(m.get("content", "")) for m in compacted)
        self.assertNotIn("benchsecret9876543210", final_text)
        cap = parse_handoff_capsule(final_text)
        self.assertIsNotNone(cap)
        assert cap is not None
        self.assertTrue(any(turn1_ask in a for a in cap.verbatim_asks))
        for constraint in constraints:
            self.assertTrue(
                any(constraint in d for d in cap.decisions_and_constraints),
                f"Missing constraint: {constraint}",
            )
        self.assertTrue(any("neon/handoff-capsule-and-live-cap" in a for a in cap.active_artifacts))
        self.assertTrue(any("acd77ab" in a for a in cap.active_artifacts))
        self.assertTrue(any("pull/1" in a for a in cap.active_artifacts))

    def test_prune_needs_session_store_forwards_to_wrapped_compressor(self) -> None:
        comp_true = _ForgetfulCompressor(threshold_tokens=180_000)
        comp_true.prune_needs_session_store = True
        engine_true = IdleCompactEngine(config=IdleCompactConfig(), compressor=comp_true)
        self.assertTrue(engine_true.prune_needs_session_store)

        comp_false = _ForgetfulCompressor(threshold_tokens=180_000)
        comp_false.prune_needs_session_store = False
        engine_false = IdleCompactEngine(config=IdleCompactConfig(), compressor=comp_false)
        self.assertFalse(engine_false.prune_needs_session_store)

        # Default ContextCompressor on Hermes sets prune_needs_session_store=True;
        # verify the wrapper surfaces it to agent.turn_preflight._proactive_tool_result_prune.
        try:
            from agent.context_compressor import ContextCompressor
        except ImportError:
            return
        real_cc = ContextCompressor(model="claude-opus-5-5")
        wrapped = IdleCompactEngine(config=IdleCompactConfig(), compressor=real_cc)
        self.assertTrue(bool(getattr(real_cc, "prune_needs_session_store", False)))
        self.assertTrue(wrapped.prune_needs_session_store)


if __name__ == "__main__":
    unittest.main()
