"""Deterministic zero-LLM handoff capsule extraction, carryover, and JSON tool-envelope trimming.

Pure Python stdlib only — no network calls, no LLM calls, no private Hermes imports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

CAPSULE_VERSION: str = "v1"
CAPSULE_BEGIN: str = f"[HANDOFF_CAPSULE {CAPSULE_VERSION}]"
CAPSULE_END: str = "[/HANDOFF_CAPSULE]"

DEFAULT_CAPSULE_MAX_CHARS: int = 3_200
DEFAULT_TOOL_ENVELOPE_TRIM_CHARS: int = 2_500

# Hermes ContextCompressor's end-of-summary delimiter (mirrored as a pure string constant
# so this module stays decoupled from private Hermes internals).
SUMMARY_END_MARKER: str = (
    "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"
)

PRESERVED_TOOL_KEYS: tuple[str, ...] = (
    "ok",
    "success",
    "status",
    "exit_code",
    "returncode",
    "error",
    "stderr",
    "path",
    "file",
    "file_path",
    "command",
    "cmd",
    "url",
    "pr_url",
    "branch",
    "commit",
    "sha",
)
_PRESERVED_TOOL_KEYS_LOWER: frozenset[str] = frozenset(PRESERVED_TOOL_KEYS)

# Section headings in canonical render order.
_SECTION_HEADINGS: tuple[tuple[str, str], ...] = (
    ("verbatim_asks", "## Verbatim Owner Asks"),
    ("decisions_and_constraints", "## Decisions & Constraints"),
    ("active_artifacts", "## Active Artifacts"),
    ("open_blockers", "## Open Blockers"),
    ("verification_receipts", "## Verification Receipts"),
)
_HEADING_TO_FIELD: dict[str, str] = {heading.lower(): attr for attr, heading in _SECTION_HEADINGS}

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
    CAPSULE_BEGIN,
    '[Cronjob "',
    "[IMPORTANT: Background process ",
    "[System:",
    "[PRIOR CONTEXT",
    "[Your active task list was preserved across context compression]",
    "Continue from the compressed conversation context above.",
    "Message from 🤖 ",
)

_TRIVIAL_USER_REPLIES: frozenset[str] = frozenset(
    {
        "ok",
        "okay",
        "k",
        "yes",
        "yep",
        "yeah",
        "yup",
        "no",
        "nope",
        "sure",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "continue",
        "go",
        "go ahead",
        "proceed",
        "lgtm",
        "looks good",
        "sounds good",
        "nice",
        "great",
        "cool",
        "done",
        "ping",
    }
)

# ── Secret / token redaction patterns ────────────────────────────────────────

_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PROVIDER_TOKEN_RE = re.compile(
    r"(?:"
    r"sk-ant-[A-Za-z0-9_\-]{12,}"
    r"|sk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_\-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|glpat-[A-Za-z0-9_\-]{16,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{10,}"
    r"|AIza[0-9A-Za-z_\-]{25,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|pypi-[A-Za-z0-9_\-]{20,}"
    r"|npm_[A-Za-z0-9]{20,}"
    r"|eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{8,}"
    r")"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(Authorization\s*[:=]\s*(?:Bearer|Basic|Token)\s+)([^\s'\"`,;\]]+)"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9_\-\.=+/]{16,})")
_URL_CREDENTIALS_RE = re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@")

# Matches key=value / "key": "value" for secret key names (explicitly avoids
# plural *_tokens like threshold_tokens=180000 or pure integer counters).
_SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (
        ["']?
        [A-Z0-9_-]*
        (?:
            api[_-]?key
            | secret(?:[_-]?key)?
            | client[_-]?secret
            | access[_-]?token
            | refresh[_-]?token
            | auth[_-]?token
            | bearer[_-]?token
            | bot[_-]?token
            | session[_-]?token
            | github[_-]?token
            | gitlab[_-]?token
            | slack[_-]?token
            | private[_-]?key
            | access[_-]?key(?:[_-]?id)?
            | password
            | passwd
            | webhook[_-]?secret
        )
        ["']?
        \s*[:=]\s*
        ["']?
    )
    ([A-Za-z0-9_\-\./+=!@#$%^&*]{8,})
    (["']?)
    """
)

# ── Capsule parsing & extraction regexes ─────────────────────────────────────

_CAPSULE_BLOCK_RE = re.compile(
    r"\[HANDOFF_CAPSULE\s+v\d+\][\s\S]*?\[/HANDOFF_CAPSULE\]",
    re.IGNORECASE,
)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?;])\s+(?=[A-Z0-9`\"'\-]))")

_DECISION_CUE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:must\s+not|must|never|always|do\s+not|don['’]t|cannot|can['’]t|avoid|prefer|require[ds]?|"
    r"strictly|only\s+use|pure\s+python|zero\s+(?:new|external|third[- ]party|llm)|"
    r"no\s+new\s+(?:heavy\s+)?(?:third[- ]party\s+)?dep(?:endenc(?:y|ies)|s)?|"
    r"backwards?\s+compatib(?:le|ility)|read[- ]only|fail[- ]open|keep\s+.*?\s+intact|"
    r"preserve\s+100%|decision:|constraint:|rule:|requirement:|chosen\s+approach:|"
    r"decided\s+to|we\s+will|will\s+use|going\s+with|stick\s+with|target\s+branch)\b"
    r")"
)

_PR_URL_RE = re.compile(r"https?://(?:github\.com|gitlab\.com)/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+/(?:pull|merge_requests)/\d+")
_REPO_PR_REF_RE = re.compile(r"\b([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+#\d+)\b")
_PLAIN_PR_REF_RE = re.compile(r"(?i)\b(?:PR|pull\s+request)\s*#(\d+)\b")

_BRANCH_RE = re.compile(
    r"(?i)(?:"
    r"(?:on\s+)?branch\s+[`'\"]?([A-Za-z0-9][A-Za-z0-9._/\-]{2,80})[`'\"]?"
    r"|git\s+(?:checkout\s+-b|switch\s+-c|worktree\s+add\s+-b)\s+([A-Za-z0-9][A-Za-z0-9._/\-]{2,80})"
    r"|git\s+push\s+(?:-u\s+)?origin\s+([A-Za-z0-9][A-Za-z0-9._/\-]{2,80})"
    r")"
)
_BRANCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "from",
        "with",
        "that",
        "this",
        "into",
        "onto",
        "here",
        "name",
        "targeting",
        "cleanly",
        "directly",
    }
)

_COMMIT_SHA_RE = re.compile(
    r"(?i)\b(?:commit|sha|head|at|rev(?:ision)?|base)\s+[`'\"]?([0-9a-f]{7,40})[`'\"]?\b"
)

_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/@])("
    r"(?:(?:/Users/|/workspace/|/mnt/|~/)[A-Za-z0-9._/\-]+)"
    r"|(?:(?:[A-Za-z0-9_.\-]+/)+[A-Za-z0-9_.\-]+\.(?:py|ts|tsx|js|jsx|yaml|yml|json|toml|md|rs|go|sh|sql|css|html|cfg|ini))"
    r"|(?:[A-Za-z0-9_.\-]+\.(?:py|ts|tsx|js|jsx|yaml|yml|json|toml|md|rs|go|sh))"
    r")(?![A-Za-z0-9_])"
)

_PYTEST_PASS_RE = re.compile(
    r"(\d+\s+passed(?:,\s*\d+\s+(?:skipped|xfailed|warnings?))?(?:\s+in\s+[0-9.]+s)?)",
    re.IGNORECASE,
)
_UNITTEST_PASS_RE = re.compile(r"(Ran\s+\d+\s+tests?\s+in\s+[0-9.]+s[\s\S]{0,40}?\bOK\b)")
_VALIDATE_PASS_RE = re.compile(r"(Validation passed\.?)", re.IGNORECASE)
_GENERIC_PASS_RE = re.compile(
    r"(?i)\b(\d+\s+passing|\d+\s+tests?\s+passed|all\s+\d*\s*tests?\s+pass(?:ed|ing)?|0\s+failed)\b"
)

_ERROR_LINE_RE = re.compile(
    r"((?:AttributeError|AssertionError|TypeError|ValueError|ImportError|ModuleNotFoundError|"
    r"SyntaxError|RuntimeError|KeyError|IndexError|FileNotFoundError|PermissionError|"
    r"ZeroDivisionError|NameError|OSError|TimeoutError|ConnectionError)\s*:\s*[^\n]{3,200})"
)
_PYTEST_FAIL_RE = re.compile(
    r"(\d+\s+failed(?:,\s*\d+\s+passed)?[^\n]{0,80}|FAILED\s+[A-Za-z0-9_./:\-\[\]]+[^\n]{0,120})"
)
_EXPLICIT_BLOCKER_RE = re.compile(
    r"(?i)(?:\bBLOCKER\s*:\s*([^\n]{8,200})|\bblocked\s+(?:on|by)\s+([^\n.]{6,180})|\bstill\s+failing\s*[:\-]?\s*([^\n.]{6,180}))"
)
_RESOLUTION_CUE_RE = re.compile(
    r"(?i)\b(?:fixed|resolved|all\s+tests?\s+pass(?:ed|ing)?|green\s+ci|0\s+failed|validation\s+passed)\b"
)


# ── Utility helpers ──────────────────────────────────────────────────────────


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


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _truncate_item(text: str, max_len: int) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 4:
        return cleaned[:max_len]
    return cleaned[: max_len - 3].rstrip() + "..."


def _dedup_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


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


def _extract_live_user_text(msg: Mapping[str, Any]) -> str:
    """Return only human-authored user text from a user row (handles merged summary carriers)."""
    if msg.get("role") != "user":
        return ""
    raw = _extract_text(msg.get("content"))
    if SUMMARY_END_MARKER in raw:
        _, _, remainder = raw.rpartition(SUMMARY_END_MARKER)
        remainder = strip_handoff_capsules(remainder).strip()
        return remainder
    if _is_synthetic_message(msg):
        return ""
    return strip_handoff_capsules(raw).strip()


def _looks_like_real_hex_sha(candidate: str) -> bool:
    if len(candidate) < 7 or len(candidate) > 40:
        return False
    has_digit = any(ch.isdigit() for ch in candidate)
    has_alpha = any("a" <= ch.lower() <= "f" for ch in candidate)
    return has_digit and has_alpha


def _retain_anchor_and_recent(
    items: Sequence[str],
    *,
    max_items: int,
    anchor_count: int = 0,
) -> list[str]:
    """Deduplicate items while keeping the earliest ``anchor_count`` plus most recent tail."""
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in items:
        item = _collapse_ws(raw)
        if not item:
            continue
        key = _dedup_key(item)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    if len(deduped) <= max_items:
        return deduped
    if anchor_count <= 0:
        return deduped[-max_items:]
    anchors = deduped[: min(anchor_count, max_items)]
    tail_slots = max_items - len(anchors)
    if tail_slots <= 0:
        return anchors
    return anchors + deduped[-tail_slots:]


def _dedup_recent_priority(items: Sequence[str], *, max_items: Optional[int]) -> list[str]:
    """Keep unique items ordered oldest-to-newest, refreshing position on re-mention."""
    ordered: list[tuple[str, str]] = []
    index_by_key: dict[str, int] = {}
    for raw in items:
        item = _collapse_ws(raw)
        if not item:
            continue
        key = _dedup_key(item)
        if not key:
            continue
        if key in index_by_key:
            ordered[index_by_key[key]] = ("", "")
        index_by_key[key] = len(ordered)
        ordered.append((key, item))
    compact = [val for _, val in ordered if val]
    if max_items is None or max_items <= 0:
        return compact
    return compact[-max_items:]


def _retain_typed_artifacts(items: Sequence[str], *, max_items: int = 14) -> list[str]:
    """Deduplicate artifacts with per-type quotas so command churn never evicts PRs/branches/commits."""
    ordered = _dedup_recent_priority(items, max_items=None)
    quotas: tuple[tuple[str, int], ...] = (
        ("PR:", 3),
        ("branch:", 2),
        ("commit:", 2),
        ("file:", 5),
        ("cmd:", 2),
    )
    buckets: dict[str, list[str]] = {prefix: [] for prefix, _ in quotas}
    other: list[str] = []
    for item in ordered:
        matched = False
        for prefix, _ in quotas:
            if item.startswith(prefix):
                buckets[prefix].append(item)
                matched = True
                break
        if not matched:
            other.append(item)

    result: list[str] = []
    for prefix, limit in quotas:
        result.extend(buckets[prefix][-limit:])
    if other:
        remaining = max(0, max_items - len(result))
        if remaining > 0:
            result.extend(other[-remaining:])
    return result[:max_items]


# ── Secret Redaction ─────────────────────────────────────────────────────────


def _redact_secret_assignment(match: re.Match[str]) -> str:
    prefix, value, quote = match.group(1), match.group(2), match.group(3)
    # Never redact already-redacted placeholders, pure integer counts, or simple booleans.
    lowered = value.lower()
    if lowered in {"true", "false", "none", "null", "redacted", "[redacted]"}:
        return match.group(0)
    if value.isdigit():
        return match.group(0)
    if not any(ch.isalpha() for ch in value):
        return match.group(0)
    return f"{prefix}[REDACTED]{quote}"


def redact_secrets(text: str) -> str:
    """Deterministically scrub API keys, tokens, credentials, JWTs, and private keys."""
    if not isinstance(text, str) or not text:
        return ""
    out = _PEM_PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    out = _URL_CREDENTIALS_RE.sub(r"\1\2:[REDACTED]@", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", out)
    out = _PROVIDER_TOKEN_RE.sub("[REDACTED]", out)
    out = _SECRET_ASSIGNMENT_RE.sub(_redact_secret_assignment, out)
    return out


# ── HandoffCapsule data model, render, parse, strip ──────────────────────────


@dataclass
class HandoffCapsule:
    """Deterministic working-state snapshot carried across context compactions."""

    verbatim_asks: list[str] = field(default_factory=list)
    decisions_and_constraints: list[str] = field(default_factory=list)
    active_artifacts: list[str] = field(default_factory=list)
    open_blockers: list[str] = field(default_factory=list)
    verification_receipts: list[str] = field(default_factory=list)
    compaction_round: int = 1

    def is_empty(self) -> bool:
        return not any(
            (
                self.verbatim_asks,
                self.decisions_and_constraints,
                self.active_artifacts,
                self.open_blockers,
                self.verification_receipts,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": CAPSULE_VERSION,
            "compaction_round": self.compaction_round,
            "verbatim_asks": list(self.verbatim_asks),
            "decisions_and_constraints": list(self.decisions_and_constraints),
            "active_artifacts": list(self.active_artifacts),
            "open_blockers": list(self.open_blockers),
            "verification_receipts": list(self.verification_receipts),
        }


def strip_handoff_capsules(text: str) -> str:
    """Remove all ``[HANDOFF_CAPSULE v1]...[/HANDOFF_CAPSULE]`` blocks from ``text``."""
    if not isinstance(text, str) or CAPSULE_BEGIN[:16] not in text.upper():
        return text if isinstance(text, str) else ""
    stripped = _CAPSULE_BLOCK_RE.sub("", text)
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped.strip()


def parse_handoff_capsule(text: str) -> Optional[HandoffCapsule]:
    """Parse one or more ``[HANDOFF_CAPSULE v1]`` blocks from ``text``, or return ``None``."""
    if not isinstance(text, str) or not text:
        return None
    matches = _CAPSULE_BLOCK_RE.findall(text)
    if not matches:
        return None

    capsule = HandoffCapsule(compaction_round=0)
    for block in matches:
        current_field: Optional[str] = None
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.upper().startswith("[HANDOFF_CAPSULE") or line.upper() == CAPSULE_END:
                continue
            if line.lower().startswith("round:"):
                try:
                    parsed_round = int(line.split(":", 1)[1].strip())
                    if parsed_round > capsule.compaction_round:
                        capsule.compaction_round = parsed_round
                except ValueError:
                    pass
                continue
            mapped = _HEADING_TO_FIELD.get(line.lower())
            if mapped is not None:
                current_field = mapped
                continue
            if current_field is not None and line.startswith("- "):
                item = line[2:].strip()
                if item:
                    getattr(capsule, current_field).append(item)

    if capsule.compaction_round <= 0:
        capsule.compaction_round = 1
    return capsule


def _render_sections_within_budget(
    capsule: HandoffCapsule,
    *,
    max_chars: int,
) -> str:
    header = f"{CAPSULE_BEGIN}\nround: {max(1, int(capsule.compaction_round))}"
    footer = CAPSULE_END

    # First try full render without dropping anything.
    full_parts = [header]
    for attr, heading in _SECTION_HEADINGS:
        items = [redact_secrets(_collapse_ws(i)) for i in getattr(capsule, attr) if _collapse_ws(i)]
        if not items:
            continue
        full_parts.append(heading)
        full_parts.extend(f"- {item}" for item in items)
    full_parts.append(footer)
    full_text = "\n".join(full_parts)
    if max_chars <= 0 or len(full_text) <= max_chars:
        return full_text

    # Budget-constrained render: allocate weighted budgets to populated sections,
    # preserving anchor asks & standing constraints first.
    weights: dict[str, float] = {
        "verbatim_asks": 0.30,
        "decisions_and_constraints": 0.28,
        "active_artifacts": 0.18,
        "open_blockers": 0.12,
        "verification_receipts": 0.12,
    }
    anchor_counts: dict[str, int] = {
        "verbatim_asks": 2,
        "decisions_and_constraints": 4,
        "active_artifacts": 0,
        "open_blockers": 0,
        "verification_receipts": 0,
    }

    sanitized_by_attr: dict[str, list[str]] = {}
    for attr, _ in _SECTION_HEADINGS:
        items = [redact_secrets(_collapse_ws(i)) for i in getattr(capsule, attr) if _collapse_ws(i)]
        if items:
            sanitized_by_attr[attr] = items

    overhead = len(header) + len(footer) + 2
    available = max(80, max_chars - overhead)
    total_weight = sum(weights[a] for a in sanitized_by_attr) or 1.0

    # Iterative budget allocation: sections needing less than their share donate leftover chars.
    budgets: dict[str, int] = {
        a: max(48, int(available * (weights[a] / total_weight)))
        for a in sanitized_by_attr
    }

    def _fit_section(attr: str, heading: str, items: list[str], budget: int) -> list[str]:
        if budget <= len(heading) + 8:
            return []
        body_budget = budget - len(heading) - 1
        anchors = anchor_counts[attr]
        # Order priority: anchors first, then newest items.
        ordered_indices: list[int] = []
        n = len(items)
        for i in range(min(anchors, n)):
            ordered_indices.append(i)
        for i in range(n - 1, min(anchors, n) - 1, -1):
            ordered_indices.append(i)

        chosen_indices: list[int] = []
        used = 0
        for idx in ordered_indices:
            raw_item = items[idx]
            line_len = len(raw_item) + 3  # "- " + "\n"
            if used + line_len <= body_budget:
                chosen_indices.append(idx)
                used += line_len
            elif not chosen_indices:
                # Guarantee at least the highest-priority item fits cleanly truncated.
                room = max(24, body_budget - 3)
                items[idx] = _truncate_item(raw_item, room)
                chosen_indices.append(idx)
                used += len(items[idx]) + 3
                break
        if not chosen_indices:
            return []
        chosen_indices.sort()
        return [heading] + [f"- {items[i]}" for i in chosen_indices]

    rendered_sections: dict[str, list[str]] = {}
    for attr, heading in _SECTION_HEADINGS:
        if attr not in sanitized_by_attr:
            continue
        items_copy = list(sanitized_by_attr[attr])
        rendered_sections[attr] = _fit_section(attr, heading, items_copy, budgets[attr])

    def _join(sections_map: Mapping[str, list[str]]) -> str:
        lines = [header]
        for attr, _ in _SECTION_HEADINGS:
            lines.extend(sections_map.get(attr, ()))
        lines.append(footer)
        return "\n".join(lines)

    out = _join(rendered_sections)
    # Trim lowest-priority sections' tail bullets if rounding pushed slightly over max_chars.
    trim_order = (
        "verification_receipts",
        "open_blockers",
        "active_artifacts",
        "decisions_and_constraints",
        "verbatim_asks",
    )
    while len(out) > max_chars:
        changed = False
        for attr in trim_order:
            sec = rendered_sections.get(attr)
            if not sec:
                continue
            if len(sec) > 2:
                sec.pop()
                changed = True
                break
            elif len(sec) == 2 and attr != "verbatim_asks":
                rendered_sections[attr] = []
                changed = True
                break
        if not changed:
            # Final hard clamp on the single remaining ask bullet so footer always stays intact.
            asks_sec = rendered_sections.get("verbatim_asks")
            if asks_sec and len(asks_sec) >= 2:
                excess = len(out) - max_chars
                bullet = asks_sec[1]
                new_len = max(12, len(bullet) - excess - 3)
                asks_sec[1] = bullet[:new_len].rstrip() + "..."
                out = _join(rendered_sections)
            break
        out = _join(rendered_sections)
    return out


def render_handoff_capsule(
    capsule: HandoffCapsule,
    *,
    max_chars: int = DEFAULT_CAPSULE_MAX_CHARS,
) -> str:
    """Render a ``HandoffCapsule`` into a compact ``[HANDOFF_CAPSULE v1]`` block."""
    if capsule.is_empty():
        return ""
    return _render_sections_within_budget(capsule, max_chars=max_chars)


# ── Capsule Extraction ───────────────────────────────────────────────────────


def _parse_tool_json(text: str) -> Optional[dict[str, Any]]:
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _extract_decisions_from_text(text: str) -> list[str]:
    no_code = _FENCED_CODE_RE.sub(" ", text)
    results: list[str] = []
    for raw_chunk in _SENTENCE_SPLIT_RE.split(no_code):
        chunk = _collapse_ws(raw_chunk.lstrip("-*•0123456789.) "))
        if len(chunk) < 16:
            continue
        # Skip raw JSON blobs, tracebacks, or questions without clear constraints.
        if chunk.startswith(("{", "[", "Traceback", "File \"")):
            continue
        if chunk.endswith("?") and not re.search(r"(?i)\b(?:must|never|always|do not|don't)\b", chunk):
            continue
        if _DECISION_CUE_RE.search(chunk):
            results.append(_truncate_item(redact_secrets(chunk), 220))
    return results


def _extract_artifacts_from_text(text: str) -> list[str]:
    artifacts: list[str] = []
    # Strip URLs after extracting PR URLs so file-path regex doesn't match URL path segments.
    for pr_url in _PR_URL_RE.findall(text):
        artifacts.append(f"PR: {pr_url}")
    for repo_pr in _REPO_PR_REF_RE.findall(text):
        artifacts.append(f"PR: {repo_pr}")
    for pr_num in _PLAIN_PR_REF_RE.findall(text):
        artifacts.append(f"PR: #{pr_num}")

    for match in _BRANCH_RE.finditer(text):
        branch = next((g for g in match.groups() if g), "")
        branch = branch.strip("`'\"").rstrip(".,;:)")
        if (
            branch
            and branch.lower() not in _BRANCH_STOPWORDS
            and not branch.startswith(("http://", "https://", "-"))
            and len(branch) >= 3
        ):
            artifacts.append(f"branch: {branch}")

    for sha in _COMMIT_SHA_RE.findall(text):
        if _looks_like_real_hex_sha(sha):
            artifacts.append(f"commit: {sha[:12]}")

    # Scrub URLs before scanning file paths to avoid false file-path hits inside web links.
    text_no_urls = re.sub(r"https?://\S+", " ", text)
    for raw_path in _FILE_PATH_RE.findall(text_no_urls):
        path = raw_path.rstrip(".,;:)'\"")
        if not path or "__pycache__" in path or path.endswith(".pyc"):
            continue
        if path.startswith(("/tmp/", "/var/")):
            continue
        artifacts.append(f"file: {path}")

    return artifacts


def _extract_artifacts_from_tool_calls(msg: Mapping[str, Any]) -> list[str]:
    artifacts: list[str] = []
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return artifacts
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        raw_args = fn.get("arguments")
        args: Optional[Mapping[str, Any]] = None
        if isinstance(raw_args, Mapping):
            args = raw_args
        elif isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, Mapping):
                    args = loaded
            except Exception:
                args = None
        if not args:
            continue
        for key in ("path", "file_path", "file"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                artifacts.append(f"file: {val.strip()}")
        for key in ("branch",):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                artifacts.append(f"branch: {val.strip()}")
        for key in ("pr_url", "url"):
            val = args.get(key)
            if isinstance(val, str) and ("/pull/" in val or "/merge_requests/" in val):
                artifacts.append(f"PR: {val.strip()}")
        for key in ("command", "cmd"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                cmd_clean = _truncate_item(redact_secrets(val), 120)
                if re.search(r"\b(pytest|unittest|validate|git\s+(?:worktree|checkout|push)|gh\s+pr|cargo\s+test|go\s+test|npm\s+test)\b", cmd_clean):
                    artifacts.append(f"cmd: {cmd_clean}")
    return artifacts


def _extract_tool_signals(
    text: str,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(artifacts, blockers, receipts)`` from a ``role='tool'`` payload."""
    artifacts: list[str] = []
    blockers: list[str] = []
    receipts: list[str] = []

    parsed = _parse_tool_json(text)
    if parsed is not None:
        for key in ("pr_url",):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                artifacts.append(f"PR: {val.strip()}")
        for key in ("url",):
            val = parsed.get(key)
            if isinstance(val, str) and ("/pull/" in val or "/merge_requests/" in val):
                artifacts.append(f"PR: {val.strip()}")
        for key in ("path", "file", "file_path"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                artifacts.append(f"file: {val.strip()}")
        for key in ("branch",):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                artifacts.append(f"branch: {val.strip()}")

        cmd = str(parsed.get("command") or parsed.get("cmd") or "").strip()
        exit_code = parsed.get("exit_code")
        if exit_code is None:
            exit_code = parsed.get("returncode")
        ok_flag = parsed.get("ok")
        if ok_flag is None:
            ok_flag = parsed.get("success")
        status_str = str(parsed.get("status") or "").strip().lower()
        error_val = parsed.get("error")
        stderr_val = parsed.get("stderr")
        stdout_val = str(parsed.get("stdout") or parsed.get("output") or parsed.get("result") or "")
        combined_out = "\n".join(p for p in (stdout_val, str(stderr_val or ""), str(error_val or "")) if p)

        failed = (
            (isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0)
            or ok_flag is False
            or status_str in {"error", "failed", "failure"}
            or bool(error_val)
        )
        if failed:
            detail = ""
            if isinstance(error_val, str) and error_val.strip():
                detail = error_val.strip()
            else:
                err_match = _ERROR_LINE_RE.search(combined_out)
                fail_match = _PYTEST_FAIL_RE.search(combined_out)
                if err_match:
                    detail = err_match.group(1)
                elif fail_match:
                    detail = fail_match.group(1)
                elif isinstance(stderr_val, str) and stderr_val.strip():
                    detail = stderr_val.strip().splitlines()[-1]
            prefix = f"{_truncate_item(redact_secrets(cmd), 60)} " if cmd else ""
            code_part = f"(exit_code={exit_code}) " if isinstance(exit_code, int) and not isinstance(exit_code, bool) else ""
            blocker = f"{prefix}{code_part}{detail or 'tool execution failed'}".strip()
            blockers.append(_truncate_item(redact_secrets(blocker), 200))
        else:
            receipt = _match_verification_receipt(combined_out, cmd=cmd, exit_code=exit_code, ok_flag=ok_flag, status_str=status_str)
            if receipt:
                receipts.append(receipt)
        return artifacts, blockers, receipts

    # Plain-text tool output
    artifacts.extend(_extract_artifacts_from_text(text[:4_000]))
    tail_sample = text if len(text) <= 4_000 else f"{text[:1_500]}\n{text[-2_500:]}"

    exit_match = re.search(r"(?i)(?:exited\s+with\s+code|exit[_\s]?code\s*[:=])\s*(\d+)", tail_sample)
    exit_code_int = int(exit_match.group(1)) if exit_match else None

    if (exit_code_int is not None and exit_code_int != 0) or _PYTEST_FAIL_RE.search(tail_sample):
        err_match = _ERROR_LINE_RE.search(tail_sample)
        fail_match = _PYTEST_FAIL_RE.search(tail_sample)
        detail = (
            err_match.group(1)
            if err_match
            else (fail_match.group(1) if fail_match else f"command exited with code {exit_code_int}")
        )
        blockers.append(_truncate_item(redact_secrets(detail), 200))
    else:
        receipt = _match_verification_receipt(tail_sample, exit_code=exit_code_int)
        if receipt:
            receipts.append(receipt)
        else:
            err_match = _ERROR_LINE_RE.search(tail_sample)
            if err_match and exit_code_int != 0:
                blockers.append(_truncate_item(redact_secrets(err_match.group(1)), 200))

    return artifacts, blockers, receipts


def _match_verification_receipt(
    text: str,
    *,
    cmd: str = "",
    exit_code: Any = None,
    ok_flag: Any = None,
    status_str: str = "",
) -> Optional[str]:
    m = _PYTEST_PASS_RE.search(text)
    if m and not _PYTEST_FAIL_RE.search(text):
        prefix = f"{_truncate_item(redact_secrets(cmd), 60)}: " if cmd else "pytest: "
        return _truncate_item(f"{prefix}{_collapse_ws(m.group(1))}", 180)
    m = _UNITTEST_PASS_RE.search(text)
    if m:
        prefix = f"{_truncate_item(redact_secrets(cmd), 60)}: " if cmd else "unittest: "
        return _truncate_item(f"{prefix}{_collapse_ws(m.group(1))}", 180)
    m = _VALIDATE_PASS_RE.search(text)
    if m:
        prefix = f"{_truncate_item(redact_secrets(cmd), 60)}: " if cmd else ""
        return _truncate_item(f"{prefix}{_collapse_ws(m.group(1))}", 180)
    m = _GENERIC_PASS_RE.search(text)
    if m and not _PYTEST_FAIL_RE.search(text):
        prefix = f"{_truncate_item(redact_secrets(cmd), 60)}: " if cmd else ""
        return _truncate_item(f"{prefix}{_collapse_ws(m.group(1))}", 180)
    if cmd and (
        (isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code == 0)
        or ok_flag is True
        or status_str in {"ok", "passed", "success"}
    ):
        if re.search(r"\b(pytest|unittest|validate|mypy|ruff|flake8|tsc|cargo\s+test|go\s+test|npm\s+test)\b", cmd):
            return _truncate_item(f"{redact_secrets(cmd)} (exit_code=0)", 180)
    return None


def extract_handoff_capsule(
    messages: Sequence[Mapping[str, Any]],
    *,
    prior_capsule: Optional[HandoffCapsule] = None,
    max_chars: int = DEFAULT_CAPSULE_MAX_CHARS,
) -> HandoffCapsule:
    """Deterministically extract and merge a ``HandoffCapsule`` from ``messages``.

    If ``messages`` already contains an earlier ``[HANDOFF_CAPSULE v1]`` block (from a
    previous compaction) or ``prior_capsule`` is supplied, its items are parsed and merged
    FIRST so original owner asks and standing decisions/constraints survive arbitrary
    numbers of consecutive compactions without context rot.
    """
    prior_asks: list[str] = []
    prior_decisions: list[str] = []
    prior_artifacts: list[str] = []
    prior_blockers: list[str] = []
    prior_receipts: list[str] = []
    max_prior_round = 0

    def _absorb_prior(cap: HandoffCapsule) -> None:
        nonlocal max_prior_round
        if cap.compaction_round > max_prior_round:
            max_prior_round = cap.compaction_round
        prior_asks.extend(cap.verbatim_asks)
        prior_decisions.extend(cap.decisions_and_constraints)
        prior_artifacts.extend(cap.active_artifacts)
        prior_blockers.extend(cap.open_blockers)
        prior_receipts.extend(cap.verification_receipts)

    if prior_capsule is not None and not prior_capsule.is_empty():
        _absorb_prior(prior_capsule)

    # Pass 1: discover any embedded capsules from earlier compaction rounds.
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        raw_text = _extract_text(msg.get("content"))
        if CAPSULE_BEGIN[:16] in raw_text.upper():
            parsed = parse_handoff_capsule(raw_text)
            if parsed is not None:
                _absorb_prior(parsed)

    new_asks: list[str] = []
    fallback_short_asks: list[str] = []
    new_decisions: list[str] = []
    new_artifacts: list[str] = []
    # Track blockers & passing verifications by message index so resolved test errors clear.
    indexed_blockers: list[tuple[int, str, bool]] = []  # (idx, text, is_explicit_human)
    new_receipts: list[str] = []
    last_pass_idx: int = -1

    # Pass 2: extract fresh signal from conversation turns.
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            continue

        raw_text = _extract_text(msg.get("content"))
        clean_text = strip_handoff_capsules(raw_text)

        if role == "user":
            live_text = _extract_live_user_text(msg)
            if not live_text:
                continue
            collapsed = _collapse_ws(redact_secrets(live_text))
            lowered = collapsed.lower().rstrip(".!? ")
            if lowered in _TRIVIAL_USER_REPLIES or len(collapsed) < 8:
                fallback_short_asks.append(_truncate_item(collapsed, 260))
            else:
                new_asks.append(_truncate_item(collapsed, 260))
            new_decisions.extend(_extract_decisions_from_text(live_text))
            new_artifacts.extend(_extract_artifacts_from_text(live_text))
            for m in _EXPLICIT_BLOCKER_RE.finditer(live_text):
                blocker_text = next((g for g in m.groups() if g), "")
                if blocker_text:
                    indexed_blockers.append((idx, _truncate_item(redact_secrets(blocker_text), 200), True))

        elif role == "assistant":
            new_artifacts.extend(_extract_artifacts_from_tool_calls(msg))
            if not clean_text.strip() or bool(msg.get("_compressed_summary")):
                continue
            new_decisions.extend(_extract_decisions_from_text(clean_text))
            new_artifacts.extend(_extract_artifacts_from_text(clean_text))
            receipt = _match_verification_receipt(clean_text)
            if receipt:
                new_receipts.append(receipt)
                last_pass_idx = max(last_pass_idx, idx)
            if _RESOLUTION_CUE_RE.search(clean_text):
                last_pass_idx = max(last_pass_idx, idx)
            for m in _EXPLICIT_BLOCKER_RE.finditer(clean_text):
                blocker_text = next((g for g in m.groups() if g), "")
                if blocker_text:
                    indexed_blockers.append((idx, _truncate_item(redact_secrets(blocker_text), 200), False))

        elif role == "tool":
            t_artifacts, t_blockers, t_receipts = _extract_tool_signals(clean_text)
            new_artifacts.extend(t_artifacts)
            for b in t_blockers:
                indexed_blockers.append((idx, b, False))
            if t_receipts:
                new_receipts.extend(t_receipts)
                last_pass_idx = max(last_pass_idx, idx)

    if not prior_asks and not new_asks and fallback_short_asks:
        new_asks.extend(fallback_short_asks)

    # Resolve superseded tool failures: keep prior blockers unless a fresh passing run occurred,
    # and keep all blockers recorded AFTER the latest passing verification (or explicit human blockers).
    unresolved_blockers: list[str] = []
    if last_pass_idx < 0:
        unresolved_blockers.extend(prior_blockers)
    for b_idx, b_text, is_explicit in indexed_blockers:
        if b_idx > last_pass_idx or (is_explicit and b_idx >= last_pass_idx):
            unresolved_blockers.append(b_text)

    merged_asks = _retain_anchor_and_recent(
        [redact_secrets(x) for x in (*prior_asks, *new_asks)],
        max_items=6,
        anchor_count=2,
    )
    merged_decisions = _retain_anchor_and_recent(
        [redact_secrets(x) for x in (*prior_decisions, *new_decisions)],
        max_items=10,
        anchor_count=4,
    )
    merged_artifacts = _retain_typed_artifacts(
        [redact_secrets(x) for x in (*prior_artifacts, *new_artifacts)],
        max_items=14,
    )
    merged_blockers = _dedup_recent_priority(
        [redact_secrets(x) for x in unresolved_blockers],
        max_items=6,
    )
    merged_receipts = _dedup_recent_priority(
        [redact_secrets(x) for x in (*prior_receipts, *new_receipts)],
        max_items=6,
    )

    capsule = HandoffCapsule(
        verbatim_asks=merged_asks,
        decisions_and_constraints=merged_decisions,
        active_artifacts=merged_artifacts,
        open_blockers=merged_blockers,
        verification_receipts=merged_receipts,
        compaction_round=(max_prior_round + 1) if max_prior_round > 0 else 1,
    )

    # Validate budget alignment (no-op when within max_chars; re-parses fitted items if trimmed).
    if max_chars > 0 and not capsule.is_empty():
        rendered = render_handoff_capsule(capsule, max_chars=max_chars)
        fitted = parse_handoff_capsule(rendered)
        if fitted is not None:
            return fitted
    return capsule


# ── Deterministic JSON Tool-Envelope Trimmer ─────────────────────────────────


def _head_tail_trim(text: str, budget: int) -> str:
    """Trim ``text`` to at most ``budget`` chars keeping head+tail and exact ``[trimmed N chars]``."""
    if budget <= 0 or len(text) <= budget:
        return text
    # Marker looks like "\n...[trimmed 123456 chars]...\n" (~32 chars)
    marker_reserve = 34
    if budget <= marker_reserve + 16:
        head = max(4, budget - marker_reserve)
        trimmed_n = max(1, len(text) - head)
        return f"{text[:head]}...[trimmed {trimmed_n} chars]..."

    usable = budget - marker_reserve
    head_len = max(16, int(usable * 0.60))
    tail_len = max(16, usable - head_len)
    if head_len + tail_len >= len(text):
        return text

    trimmed_n = len(text) - head_len - tail_len
    candidate = f"{text[:head_len]}\n...[trimmed {trimmed_n} chars]...\n{text[-tail_len:]}"
    if len(candidate) > budget:
        excess = len(candidate) - budget
        shrink_tail = min(max(0, tail_len - 16), excess)
        tail_len -= shrink_tail
        excess -= shrink_tail
        if excess > 0 and head_len > 16:
            head_len = max(16, head_len - excess)
        trimmed_n = len(text) - head_len - tail_len
        candidate = f"{text[:head_len]}\n...[trimmed {trimmed_n} chars]...\n{text[-tail_len:]}"
    return candidate


def _trim_json_value(value: Any, budget: int) -> Any:
    """Trim an oversized JSON value into a compact valid-JSON preview within ``budget`` chars."""
    if isinstance(value, str):
        return _head_tail_trim(value, max(64, budget))
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(raw) <= budget:
        return value
    if isinstance(value, list):
        preview_budget = max(64, budget - 48)
        return {
            "_items": len(value),
            "_preview": _head_tail_trim(raw, preview_budget),
        }
    if isinstance(value, dict):
        preview_budget = max(64, budget - 48)
        return {
            "_keys": len(value),
            "_preview": _head_tail_trim(raw, preview_budget),
        }
    return _head_tail_trim(raw, max(64, budget))


def trim_tool_envelope(
    content: str,
    *,
    max_chars: int = DEFAULT_TOOL_ENVELOPE_TRIM_CHARS,
) -> tuple[str, int]:
    """Deterministically trim an oversized tool payload while keeping structural keys.

    Returns ``(trimmed_content, chars_trimmed)``. Payloads at or below ``max_chars``
    are returned unchanged with ``chars_trimmed == 0``.
    """
    if max_chars <= 0 or not isinstance(content, str) or len(content) <= max_chars:
        return content, 0

    original_len = len(content)
    stripped = content.lstrip()
    parsed: Any = None
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None

    if isinstance(parsed, dict):
        structural_items: list[tuple[str, Any]] = []
        payload_items: list[tuple[str, Any]] = []
        for k, v in parsed.items():
            if str(k).lower() in _PRESERVED_TOOL_KEYS_LOWER:
                structural_items.append((k, v))
            else:
                payload_items.append((k, v))

        out_obj: dict[str, Any] = {}
        # Preserve structural keys first; cap only gigantic error/stderr blobs so they
        # cannot consume 100% of max_chars while keeping scalar metadata verbatim.
        structural_blob_cap = max(220, max_chars // 4)
        for k, v in structural_items:
            if isinstance(v, str) and len(v) > structural_blob_cap and str(k).lower() in {"stderr", "error"}:
                out_obj[k] = _head_tail_trim(v, structural_blob_cap)
            elif isinstance(v, (dict, list)):
                raw_v = json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)
                if len(raw_v) > structural_blob_cap:
                    out_obj[k] = _trim_json_value(v, structural_blob_cap)
                else:
                    out_obj[k] = v
            else:
                out_obj[k] = v

        used_chars = len(json.dumps(out_obj, ensure_ascii=False, separators=(",", ":"), default=str))
        remaining = max(0, max_chars - used_chars - 24)

        max_payload_keys = 6
        kept_payload = payload_items[:max_payload_keys]
        omitted_payload = payload_items[max_payload_keys:]

        if omitted_payload:
            omitted_chars = sum(
                len(json.dumps({k: v}, ensure_ascii=False, separators=(",", ":"), default=str))
                for k, v in omitted_payload
            )
            marker_val = f"{len(omitted_payload)} keys [trimmed {omitted_chars} chars]"
            out_obj["_omitted_keys"] = marker_val
            remaining = max(0, remaining - len(marker_val) - 24)

        if kept_payload:
            # Keep small payload keys intact and divide remaining budget among oversized ones.
            serialized_sizes: list[tuple[str, Any, int]] = []
            for k, v in kept_payload:
                sz = len(json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)) + len(k) + 6
                serialized_sizes.append((k, v, sz))

            small_keys: list[tuple[str, Any, int]] = []
            large_keys: list[tuple[str, Any, int]] = []
            per_key_fair = max(120, remaining // max(1, len(serialized_sizes)))
            for item in serialized_sizes:
                if item[2] <= per_key_fair:
                    small_keys.append(item)
                else:
                    large_keys.append(item)

            for k, v, sz in small_keys:
                out_obj[k] = v
                remaining = max(0, remaining - sz)

            if large_keys:
                per_large = max(96, (remaining // len(large_keys)) - 16)
                for k, v, _ in large_keys:
                    out_obj[k] = _trim_json_value(v, per_large)

        serialized = json.dumps(out_obj, ensure_ascii=False, separators=(",", ":"), default=str)

        # Final strict ceiling enforcement pass: re-trim largest payload fields from original values
        # so we never nest two [trimmed N chars] markers inside the same field.
        if len(serialized) > max_chars:
            orig_by_key = dict(kept_payload)
            for _ in range(3):
                if len(serialized) <= max_chars:
                    break
                for k, _ in kept_payload:
                    if len(serialized) <= max_chars:
                        break
                    cur = out_obj.get(k)
                    orig_v = orig_by_key[k]
                    excess = len(serialized) - max_chars
                    if isinstance(cur, str) and len(cur) > 72:
                        target = max(64, len(cur) - excess - 24)
                        out_obj[k] = _trim_json_value(orig_v, target)
                        serialized = json.dumps(out_obj, ensure_ascii=False, separators=(",", ":"), default=str)
                    elif isinstance(cur, dict) and isinstance(cur.get("_preview"), str) and len(cur["_preview"]) > 72:
                        target = max(64, len(cur["_preview"]) - excess - 24)
                        out_obj[k] = _trim_json_value(orig_v, target)
                        serialized = json.dumps(out_obj, ensure_ascii=False, separators=(",", ":"), default=str)

        if len(serialized) >= original_len:
            return content, 0
        return serialized, original_len - len(serialized)

    if isinstance(parsed, list):
        raw_compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), default=str)
        preview = _head_tail_trim(raw_compact, max(80, max_chars - 64))
        wrapped = json.dumps(
            {"_trimmed_array": True, "_items": len(parsed), "_preview": preview},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if len(wrapped) >= original_len:
            return content, 0
        return wrapped, original_len - len(wrapped)

    # Non-JSON raw tool output (stdout/stderr/file dump).
    trimmed = _head_tail_trim(content, max_chars)
    if len(trimmed) >= original_len:
        return content, 0
    return trimmed, original_len - len(trimmed)


def trim_tool_envelopes_in_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = DEFAULT_TOOL_ENVELOPE_TRIM_CHARS,
    protect_tail_count: int = 0,
) -> tuple[list[dict[str, Any]], int, int]:
    """Return ``(trimmed_messages, trimmed_msg_count, total_chars_trimmed)``.

    Only ``role == 'tool'`` messages exceeding ``max_chars`` are trimmed; caller
    message dicts are never mutated in place.
    """
    if max_chars <= 0 or not messages:
        return [dict(m) if isinstance(m, Mapping) else m for m in messages], 0, 0

    cutoff = len(messages) - max(0, protect_tail_count)
    out: list[dict[str, Any]] = []
    trimmed_msgs = 0
    total_chars_trimmed = 0

    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            out.append(msg)  # type: ignore[arg-type]
            continue
        if idx >= cutoff or msg.get("role") != "tool":
            out.append(dict(msg))
            continue

        content = msg.get("content")
        if isinstance(content, str):
            new_content, saved = trim_tool_envelope(content, max_chars=max_chars)
            if saved > 0:
                copied = dict(msg)
                copied["content"] = new_content
                out.append(copied)
                trimmed_msgs += 1
                total_chars_trimmed += saved
            else:
                out.append(dict(msg))
        elif isinstance(content, list):
            new_blocks: list[Any] = []
            msg_saved = 0
            for block in content:
                if isinstance(block, str):
                    nb, saved = trim_tool_envelope(block, max_chars=max_chars)
                    new_blocks.append(nb)
                    msg_saved += saved
                elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    nb, saved = trim_tool_envelope(block["text"], max_chars=max_chars)
                    if saved > 0:
                        bc = dict(block)
                        bc["text"] = nb
                        new_blocks.append(bc)
                        msg_saved += saved
                    else:
                        new_blocks.append(dict(block))
                else:
                    new_blocks.append(block)
            copied = dict(msg)
            copied["content"] = new_blocks
            out.append(copied)
            if msg_saved > 0:
                trimmed_msgs += 1
                total_chars_trimmed += msg_saved
        else:
            out.append(dict(msg))

    return out, trimmed_msgs, total_chars_trimmed
