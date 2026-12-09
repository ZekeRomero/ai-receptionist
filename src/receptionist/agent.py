"""The receptionist: runs the conversation and the tool loop."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from .backends import Backend
from .calendar import AppointmentBook
from .config import BusinessConfig
from .prompts import build_system_prompt
from .tools import TOOLS, Toolbox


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
    config: BusinessConfig
    backend: Backend
    book: AppointmentBook | None = None
    clock: Callable[[], datetime] = datetime.now
    max_steps: int = 6
    history: list[dict[str, Any]] = field(default_factory=list)
    handed_off: bool = False

    def __post_init__(self) -> None:
        if self.book is None:
            self.book = AppointmentBook(self.config)
        self.toolbox = Toolbox(self.config, self.book, self.clock)

    def respond(self, user_text: str) -> Reply:
        """Take one caller message and return the receptionist's reply."""
        if self.handed_off:
            return Reply("You're being connected to a team member. If the call drops, "
                         f"reach us at {self.config.phone}.", handed_off=True)

        self.history.append({"role": "user", "content": user_text})
        system = build_system_prompt(self.config, self.clock())
        events: list[ToolEvent] = []

        for _ in range(self.max_steps):
            try:
                turn = self.backend.complete(system, self.history, TOOLS)
            except Exception as exc:  # model or network failure: a caller is still waiting
                return self._fail_safe(f"model error: {type(exc).__name__}", events)
            blocks: list[dict[str, Any]] = []
            if turn.text:
                blocks.append({"type": "text", "text": turn.text})
            for call in turn.tool_calls:
                blocks.append({"type": "tool_use", "id": call.id, "name": call.name,
                               "input": call.args})
            self.history.append({"role": "assistant", "content": blocks or
                                 [{"type": "text", "text": ""}]})

            if not turn.tool_calls:
                return Reply(_clean(turn.text), tuple(events), self.handed_off)

            results = []
            for call in turn.tool_calls:
                result = self.toolbox.run(call.name, call.args)
                events.append(ToolEvent(call.name, call.args, result))
                if call.name == "transfer_to_human" and "error" not in result:
                    self.handed_off = True
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": json.dumps(result)})
            self.history.append({"role": "user", "content": results})

        # The model kept calling tools without answering.
        return self._fail_safe("agent exceeded its step limit", events)

    def _fail_safe(self, reason: str, events: list[ToolEvent]) -> Reply:
        """When the agent can't finish a turn, hand the caller to a person."""
        self.toolbox.run("transfer_to_human", {"reason": reason})
        self.handed_off = True
        return Reply("Let me get a team member to help you with this. One moment.",
                     tuple(events), handed_off=True)

    def transcript(self) -> list[dict[str, Any]]:
        """The conversation as plain records, for review or logging."""
        lines: list[dict[str, Any]] = []
        for message in self.history:
            content = message["content"]
            if isinstance(content, str):
                lines.append({"speaker": "caller", "text": content})
                continue
            for block in content:
                if block["type"] == "text" and block["text"]:
                    lines.append({"speaker": "agent", "text": _clean(block["text"])})
                elif block["type"] == "tool_use":
                    lines.append({"speaker": "tool_call", "tool": block["name"],
                                  "args": block["input"]})
                elif block["type"] == "tool_result":
                    lines.append({"speaker": "tool_result",
                                  "result": json.loads(block["content"])})
        return lines


def _clean(text: str) -> str:
    """Strip internal markers the offline backend uses to track state."""
    return text.replace(" [message]", "").strip()
