"""The receptionist: runs the conversation and the tool loop."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from . import factguard
from .backends import Backend, ModelTurn, ModelTurnError
from .calendar import AppointmentBook
from .config import BusinessConfig, Clock, business_now, business_now_aware
from .prompts import build_system_prompt
from .tools import Toolbox, tools_for

SKIPPED_AFTER_HAND_OFF = "not run: the call had already been handed to a person"


@dataclass(frozen=True)
class ToolEvent:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass(frozen=True)
class Reply:
    """What the caller hears for one message.

    `usage` sums the token counts the backend reported across the model calls
    made for this reply, plus `model_calls`, the number of those calls.
    """

    text: str
    tool_events: tuple[ToolEvent, ...] = ()
    handed_off: bool = False
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class Receptionist:
    """One conversation with one caller.

    `clock` is optional and exists for tests and replays. Without it, "now" is
    the current time in the business's configured timezone. A clock that returns
    a naive datetime is taken as business-local time.
    """

    config: BusinessConfig
    backend: Backend
    book: AppointmentBook | None = None
    clock: Clock | None = None
    max_steps: int = 6
    history: list[dict[str, Any]] = field(default_factory=list)
    handed_off: bool = False

    def __post_init__(self) -> None:
        if self.book is None:
            self.book = AppointmentBook(self.config)
        self.toolbox = Toolbox(self.config, self.book, self.clock)
        self.started_at = business_now_aware(self.config, self.clock)
        self.handoff_kind: str | None = None  # "requested" by the model, or "fail_safe"
        self._transcript: list[dict[str, Any]] = []
        self.usage: dict[str, int] = {}          # whole call, same keys as Reply.usage
        self.fact_guard_events: list[dict[str, str]] = []
        self._turn_usage: dict[str, int] = {}

    def now(self) -> datetime:
        """Business-local wall time."""
        return business_now(self.config, self.clock)

    def respond(self, user_text: str) -> Reply:
        """Take one caller message and return the receptionist's reply."""
        self._transcript.append({"speaker": "caller", "text": user_text})
        if self.handed_off:
            return self._say("You're being connected to a team member. If the call drops, "
                             f"reach us at {self.config.phone}.", ())

        self.history.append({"role": "user", "content": user_text})
        self._turn_usage = {}
        system = build_system_prompt(self.config, self.now())
        correction = ""                 # set once if the fact guard blocked a draft
        tools = tools_for(self.config)
        events: list[ToolEvent] = []

        for _ in range(self.max_steps):
            try:
                turn = self._complete(system + correction, tools)
            except Exception as exc:  # model or network failure: a caller is still waiting
                return self._fail_safe(_error_reason(exc), events)
            text = (turn.text or "").strip()
            if not text and not turn.tool_calls:
                # Nothing to say and nothing to do is a failure, not a reply.
                return self._fail_safe("model returned an empty reply", events)

            blocks: list[dict[str, Any]] = []
            if text:
                blocks.append({"type": "text", "text": text})
            for call in turn.tool_calls:
                blocks.append({"type": "tool_use", "id": call.id, "name": call.name,
                               "input": call.args})
            self.history.append({"role": "assistant", "content": blocks})

            if not turn.tool_calls:
                blocked = self._blocked_facts(text)
                if not blocked:
                    return self._say(text, events, record_history=False)
                self.history.pop()      # the draft is never sent, so it is not history
                if not correction:
                    self._note_guard(blocked, "regenerated")
                    correction = factguard.correction(blocked)
                    continue
                self._note_guard(blocked, "fallback")
                return self._say(factguard.FALLBACK_REPLY, events)
            if text:
                self._transcript.append({"speaker": "agent", "text": text})

            results = []
            for call in turn.tool_calls:
                if self.handed_off:
                    # The caller is already on their way to a person. Nothing else the
                    # model asked for in this turn runs, but the history still needs a
                    # result for every call.
                    result = {"error": SKIPPED_AFTER_HAND_OFF}
                    self._transcript.append({"speaker": "tool_call", "tool": call.name,
                                             "args": call.args, "skipped": True})
                else:
                    result = self.toolbox.run(call.name, call.args)
                    events.append(ToolEvent(call.name, call.args, result))
                    self._transcript.append({"speaker": "tool_call", "tool": call.name,
                                             "args": call.args})
                    self._transcript.append({"speaker": "tool_result", "result": result})
                    if call.name == "transfer_to_human" and "error" not in result:
                        self.handed_off = True
                        self.handoff_kind = "requested"
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": json.dumps(result)})
            self.history.append({"role": "user", "content": results})

            if self.handed_off:
                # The hand-off line is fixed text, so the model gets no further say.
                return self._say("I'm connecting you with someone on the team now. If we "
                                 f"get cut off, call {self.config.phone}.", events)

        # The model kept calling tools without answering.
        return self._fail_safe("agent exceeded its step limit", events)

    def _say(self, text: str, events: tuple[ToolEvent, ...] | list[ToolEvent],
             record_history: bool = True) -> Reply:
        """Finish a turn with `text`, keeping the transcript (and history) complete."""
        self._transcript.append({"speaker": "agent", "text": text})
        if record_history and self.history and self.history[-1]["role"] == "user":
            self.history.append({"role": "assistant",
                                 "content": [{"type": "text", "text": text}]})
        return Reply(text, tuple(events), self.handed_off, dict(self._turn_usage))

    def _complete(self, system: str, tools: list[dict[str, Any]]) -> ModelTurn:
        """One model call, with its token usage added to this reply's and the call's."""
        self._add_usage({"model_calls": 1})
        turn = self.backend.complete(system, self.history, tools)
        self._add_usage(turn.usage or {})
        return turn

    def _add_usage(self, counts: dict[str, int]) -> None:
        for totals in (self._turn_usage, self.usage):
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value

    def _blocked_facts(self, text: str) -> list[dict[str, str]]:
        """Money amounts and times in `text` that nothing backs, if the guard is on."""
        if not self.config.fact_guard:
            return []
        money, times = factguard.allowed_facts(self.config, self.history)
        return factguard.unsupported(text, money, times)

    def _note_guard(self, blocked: list[dict[str, str]], action: str) -> None:
        self.fact_guard_events += [{**item, "action": action} for item in blocked]

    def _fail_safe(self, reason: str, events: list[ToolEvent]) -> Reply:
        """When the agent can't finish a turn, hand the caller to a person."""
        args = {"reason": reason}
        result = self.toolbox.run("transfer_to_human", args)
        self._transcript.append({"speaker": "tool_call", "tool": "transfer_to_human",
                                 "args": args, "internal": True})
        self._transcript.append({"speaker": "tool_result", "result": result})
        self.handed_off = True
        self.handoff_kind = "fail_safe"
        return self._say("Let me get a team member to help you with this. One moment.", events)

    def transcript(self) -> list[dict[str, Any]]:
        """Everything that happened on the call, in order, as plain records.

        Includes what the caller said, every tool call and result, every reply the
        caller heard (fail-safe and post-hand-off lines too), hand-offs the agent
        made on its own (`internal: true`) and tool calls that were not run because
        the call had already been handed off (`skipped: true`).
        """
        return [dict(line) for line in self._transcript]


def _error_reason(exc: Exception) -> str:
    """The hand-off reason for a failed model call; unusable turns say why."""
    reason = f"model error: {type(exc).__name__}"
    return f"{reason} ({exc})" if isinstance(exc, ModelTurnError) else reason
