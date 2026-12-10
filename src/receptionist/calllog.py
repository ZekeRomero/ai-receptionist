"""A structured call log: one JSON line per call, and a summary over a log file.

    log = CallLog("calls.jsonl")
    ...                      # run the conversation
    log.record(agent)        # once, when the call ends

Each line has when the call started and ended, how many times the caller spoke,
every tool call and whether it worked, how many bookings and messages came out
of it, whether and why it was handed off, the model's token usage, and any
replies the fact guard blocked (the amount or time, never the sentence).
Callers' names, numbers and words are left out unless `include_transcript=True`.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import business_now_aware

if TYPE_CHECKING:
    from .agent import Receptionist


class CallLogError(ValueError):
    """The call log cannot be written, or a log file cannot be read."""


def call_record(agent: Receptionist, include_transcript: bool = False) -> dict[str, Any]:
    """Summarise one finished (or abandoned) conversation as a plain dict."""
    transcript = agent.transcript()
    tool_calls = []
    for index, line in enumerate(transcript):
        if line["speaker"] != "tool_call":
            continue
        if line.get("skipped"):
            tool_calls.append({"tool": line["tool"], "ok": False, "skipped": True})
            continue
        result = transcript[index + 1]["result"]
        entry: dict[str, Any] = {"tool": line["tool"], "ok": "error" not in result}
        if line.get("internal"):
            entry["internal"] = True
        if "error" in result:
            entry["error"] = str(result["error"])[:200]
        tool_calls.append(entry)
    box = agent.toolbox
    record: dict[str, Any] = {
        "business": agent.config.name,
        "started": agent.started_at.isoformat(),
        "ended": business_now_aware(agent.config, agent.clock).isoformat(),
        "turns": sum(line["speaker"] == "caller" for line in transcript),
        "tool_calls": tool_calls,
        "bookings": len(box.bookings),
        "messages": len(box.messages),
        "handed_off": agent.handed_off,
        "handoff_kind": agent.handoff_kind,
        "handoff_reason": box.transfers[-1] if agent.handed_off and box.transfers else None,
        "usage": dict(agent.usage),
        "fact_guard": [dict(event) for event in agent.fact_guard_events],
    }
    if include_transcript:
        record["transcript"] = transcript
    return record


class CallLog:
    """Appends one JSON line per call to a file."""

    def __init__(self, path: str | Path, include_transcript: bool = False):
        self.path = Path(path)
        self.include_transcript = include_transcript
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8"):
                pass                    # fail now, not after the call has happened
        except OSError as exc:
            raise CallLogError(f"cannot write call log {self.path}: "
                               f"{exc.strerror or exc}") from None

    def record(self, agent: Receptionist) -> dict[str, Any]:
        record = call_record(agent, self.include_transcript)
        try:
            with open(self.path, "a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise CallLogError(f"cannot write call log {self.path}: "
                               f"{exc.strerror or exc}") from None
        return record


def read_log(path: str | Path) -> list[dict[str, Any]]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CallLogError(f"cannot read call log {path}: "
                           f"{getattr(exc, 'strerror', None) or exc}") from None
    records = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            raise CallLogError(f"{path}, line {number}: not a JSON call record") from None
        if not isinstance(record, dict):
            raise CallLogError(f"{path}, line {number}: not a JSON call record")
        records.append(record)
    return records


def _count(record: dict[str, Any], key: str) -> int:
    value = record.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def summarize(records: list[dict[str, Any]]) -> str:
    """A short plain-text report over call records."""
    calls = len(records)
    handed = [r for r in records if r.get("handed_off")]
    turns = sum(_count(r, "turns") for r in records)
    errors = sum(1 for r in records for c in r.get("tool_calls") or []
                 if isinstance(c, dict) and not c.get("ok") and not c.get("skipped"))
    lines = [
        f"Calls: {calls}",
        f"Caller turns: {turns}" + (f" ({turns / calls:.1f} per call)" if calls else ""),
        f"Bookings: {sum(_count(r, 'bookings') for r in records)}",
        f"Messages taken: {sum(_count(r, 'messages') for r in records)}",
        f"Tool errors: {errors}",
        f"Hand-offs: {len(handed)}" + (f" ({len(handed) / calls:.0%} of calls)" if calls else ""),
    ]
    kinds = Counter(str(r.get("handoff_kind") or "unknown") for r in handed)
    labels = {"requested": "asked for by the agent", "fail_safe": "fail-safe (agent could "
              "not finish the turn)"}
    for kind, count in kinds.most_common():
        lines.append(f"  {labels.get(kind, kind)}: {count}")
    reasons = Counter(str(r.get("handoff_reason") or "no reason given") for r in handed)
    if reasons:
        lines.append("Hand-off reasons:")
        lines += [f"  {count} x {reason}" for reason, count in reasons.most_common()]
    lines += _usage_lines(records) + _guard_lines(records)
    return "\n".join(lines)


def _usage_lines(records: list[dict[str, Any]]) -> list[str]:
    """Token totals, only when some record has them (older logs and offline runs do not)."""
    usages = [r["usage"] for r in records if isinstance(r.get("usage"), dict)]
    tokens_in = sum(_count(u, "input_tokens") for u in usages)
    tokens_out = sum(_count(u, "output_tokens") for u in usages)
    if not tokens_in and not tokens_out:
        return []
    calls = sum(_count(u, "model_calls") for u in usages)
    return [f"Tokens: {tokens_in} in, {tokens_out} out over {calls} model "
            f"call{'' if calls == 1 else 's'}"]


def _guard_lines(records: list[dict[str, Any]]) -> list[str]:
    events = [e for r in records for e in r.get("fact_guard") or [] if isinstance(e, dict)]
    if not events:
        return []
    fallbacks = sum(1 for e in events if e.get("action") == "fallback")
    return [f"Fact-guard blocks: {len(events)} ({fallbacks} fell back to taking a message)"]
