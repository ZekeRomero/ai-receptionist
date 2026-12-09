"""The receptionist: runs the conversation and the tool loop."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .backends import Backend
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
    text: str
    tool_events: tuple[ToolEvent, ...] = ()
    handed_off: bool = False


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
        system = build_system_prompt(self.config, self.now())
        tools = tools_for(self.config)
        events: list[ToolEvent] = []

        for _ in range(self.max_steps):
            try:
                turn = self.backend.complete(system, self.history, tools)
            except Exception as exc:  # model or network failure: a caller is still waiting
                return self._fail_safe(f"model error: {type(exc).__name__}", events)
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
                return self._say(text, events, record_history=False)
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
        return Reply(text, tuple(events), self.handed_off)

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
