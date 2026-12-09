"""Model backends.

A backend takes the system prompt, the conversation so far and the tool
schemas, and returns the model's next turn: some text, some tool calls, or both.

- ClaudeBackend calls the Anthropic Messages API. This is the real receptionist.
- RuleBackend is a keyword matcher with no model behind it. It exists so the
  tool layer and guardrails can be demoed and tested offline, for free, with
  repeatable results. It is not a substitute for the model.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Protocol

from .config import DAYS, BusinessConfig
from .prompts import DAY_NAMES, hours_text

DEFAULT_MODEL = "claude-sonnet-5-5"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ModelTurn:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class Backend(Protocol):
    def complete(self, system: str, messages: list[dict[str, Any]],
                 tools: list[dict[str, Any]]) -> ModelTurn: ...


class ClaudeBackend:
    """Calls Claude through the Anthropic SDK (pip install 'ai-receptionist[claude]')."""

    def __init__(self, model: str | None = None, client: Any = None, max_tokens: int = 1024):
        if client is None:
            import anthropic  # imported lazily so the package works without it

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("RECEPTIONIST_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens

    def complete(self, system, messages, tools) -> ModelTurn:
        response = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            messages=messages, tools=tools,
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = tuple(
            ToolCall(b.id, b.name, dict(b.input))
            for b in response.content if b.type == "tool_use"
        )
        return ModelTurn(text.strip(), calls)


# --------------------------------------------------------------------------
# Offline rule backend
# --------------------------------------------------------------------------

_PHONE = re.compile(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_NAME = re.compile(r"(?i:my name is|this is|i'm|i am|name's)\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)")
_TIME_12 = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
_TIME_24 = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_ISO = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_ESCALATE = re.compile(
    r"manager|refund|lawyer|emergency|speak (to|with) (a |an )?(human|person|someone)|"
    r"real person|complain", re.I)
_BOOK = re.compile(r"\b(book|appointment|schedule|come in|bring (it|my)|reserve)\b", re.I)
_MESSAGE = re.compile(r"leave a message|take a message|call me back|give me a call", re.I)


def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]


def _find_day(text: str, today: date) -> date | None:
    lowered = text.lower()
    if m := _ISO.search(text):
        try:
            return date.fromisoformat(m.group(1))
        except ValueError:
            return None
    if "tomorrow" in lowered:
        return today + timedelta(days=1)
    if "today" in lowered:
        return today
    for index, day in enumerate(DAYS):
        if re.search(rf"\b{DAY_NAMES[day].lower()}\b", lowered):
            return today + timedelta(days=(index - today.weekday()) % 7)
    return None


def _find_time(text: str) -> str | None:
    text = _PHONE.sub(" ", text)
    if m := _TIME_12.search(text):
        hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return f"{hour:02d}:{int(m.group(2) or 0):02d}"
    if m := _TIME_24.search(text):
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    return None


def _latest(texts: list[str], finder: Callable[[str], Any]) -> Any:
    for text in reversed(texts):
        if (found := finder(text)) is not None:
            return found
    return None


_FILLER = {"have", "does", "with", "your", "that", "this", "what", "when", "where", "work",
           "offer", "there", "they", "will", "from", "about", "would", "could", "need"}


def _content_words(text: str) -> set[str]:
    """Words that carry the topic of a question, so 'do you work on X' matches on X."""
    return {w for w in re.findall(r"[a-z]{4,}", text)} - _FILLER


def _pretty(hhmm: str) -> str:
    return datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p").lstrip("0")


@dataclass
class RuleBackend:
    config: BusinessConfig
    clock: Callable[[], datetime] = datetime.now
    _counter: int = field(default=0, repr=False)

    def _call(self, tool: str, /, **args: Any) -> ModelTurn:
        self._counter += 1
        return ModelTurn(tool_calls=(ToolCall(f"rule_{self._counter}", tool, args),))

    def complete(self, system, messages, tools) -> ModelTurn:
        last = messages[-1]
        texts = _user_texts(messages)
        if isinstance(last["content"], list):  # tool results came back
            return self._after_tool(messages, texts)
        return self._after_user(messages, texts)

    # -- caller said something ------------------------------------------------
    def _after_user(self, messages, texts) -> ModelTurn:
        text = texts[-1]
        lowered = text.lower()
        details = self._details(texts)

        if _ESCALATE.search(text):
            return self._call("transfer_to_human", reason=text[:200])

        if _MESSAGE.search(text) or self._awaiting(messages, "message"):
            if details["name"] and details["phone"]:
                body = next((t for t in reversed(texts) if _MESSAGE.search(t)), text)
                return self._call("take_message", name=details["name"],
                                  phone=details["phone"], message=body, urgent=False)
            return ModelTurn("Happy to take a message. What's your name and the best "
                             "number to reach you? [message]")

        booking_active = any(_BOOK.search(t) for t in texts) and not self._booked(messages)
        if _BOOK.search(text) or booking_active:
            if details["day"] is None:
                return ModelTurn("Sure, I can get you on the schedule. What day works for you?")
            return self._call("check_availability", date=details["day"].isoformat())

        if re.search(r"\b(hours?|open|close|closing)\b", lowered):
            return ModelTurn("Our hours are:\n" + hours_text(self.config))
        if re.search(r"\b(address|where|located|location|directions)\b", lowered):
            return ModelTurn(f"We're at {self.config.address}." if self.config.address
                             else "I don't have our address on hand. Can I take a message?")
        if re.search(r"\b(price|cost|how much|services?)\b|what do you (do|offer)", lowered):
            for service in self.config.services:
                if service.name.lower() in lowered:
                    return ModelTurn(f"{service.name}: {service.price or 'please call for pricing'}.")
            listing = "; ".join(f"{s.name} ({s.price})" if s.price else s.name
                                for s in self.config.services)
            return ModelTurn(f"Here's what we offer: {listing}." if listing
                             else "I don't have a price list. Can I take a message?")
        asked = _content_words(lowered)
        for question, answer in self.config.faq:
            topic = _content_words(question.lower())
            if topic and len(topic & asked) / len(topic) >= 0.5:
                return ModelTurn(answer)
        return ModelTurn("I'm not sure about that one. I can share our hours and services, "
                         "book an appointment, or take a message for the team.")

    # -- a tool just ran --------------------------------------------------------
    def _after_tool(self, messages, texts) -> ModelTurn:
        call = next(b for b in messages[-2]["content"] if b["type"] == "tool_use")
        result = json.loads(messages[-1]["content"][0]["content"])
        details = self._details(texts)

        if "error" in result:
            return ModelTurn(f"Sorry, that didn't work: {result['error']}. "
                             "Would another time work?")
        if call["name"] == "transfer_to_human":
            return ModelTurn("I'm connecting you with someone on the team now. If we get cut "
                             f"off, call {result['fallback_phone']}.")
        if call["name"] == "take_message":
            return ModelTurn("Got it. I've passed your message to the team and someone "
                             "will call you back.")
        if call["name"] == "book_appointment":
            day = date.fromisoformat(result["date"])
            return ModelTurn(f"You're booked for {day:%A, %B %d} at {_pretty(result['time'])}, "
                             f"{result['name']}. See you then.")
        # check_availability
        day = date.fromisoformat(result["date"])
        slots = result["open_slots"]
        if not slots:
            reason = "We're closed" if result["closed"] else "We're fully booked"
            return ModelTurn(f"{reason} on {day:%A, %B %d}. Is there another day that works?")
        wanted = details["time"]
        if wanted and wanted in slots:
            if details["name"] and details["phone"]:
                return self._call("book_appointment", date=result["date"], time=wanted,
                                  name=details["name"], phone=details["phone"],
                                  service=details["service"])
            return ModelTurn(f"{_pretty(wanted)} on {day:%A} is open. What's your name and a "
                             "good callback number?")
        prefix = f"{_pretty(wanted)} isn't available. " if wanted else ""
        return ModelTurn(prefix + f"On {day:%A, %B %d} I have "
                         + ", ".join(_pretty(s) for s in slots) + ". Which works best?")

    # -- helpers --------------------------------------------------------------
    def _details(self, texts: list[str]) -> dict[str, Any]:
        today = self.clock().date()
        phone = _latest(texts, lambda t: (m.group(0) if (m := _PHONE.search(t)) else None))
        name = _latest(texts, lambda t: (m.group(1) if (m := _NAME.search(t)) else None))
        service = _latest(texts, lambda t: next(
            (s.name for s in self.config.services if s.name.lower() in t.lower()), None))
        return {"day": _latest(texts, lambda t: _find_day(t, today)),
                "time": _latest(texts, _find_time),
                "name": name, "phone": phone, "service": service or ""}

    @staticmethod
    def _booked(messages) -> bool:
        """True if the most recent booking attempt in this conversation succeeded."""
        for message in reversed(messages):
            if message["role"] == "user" and isinstance(message["content"], list):
                result = json.loads(message["content"][0]["content"])
                if result.get("booked"):
                    return True
            if message["role"] == "user" and isinstance(message["content"], str) \
                    and _BOOK.search(message["content"]):
                return False
        return False

    @staticmethod
    def _awaiting(messages, marker: str) -> bool:
        """True if our previous turn asked for details to finish a message."""
        for message in reversed(messages[:-1]):
            if message["role"] == "assistant":
                return any(b["type"] == "text" and f"[{marker}]" in b["text"]
                           for b in message["content"])
        return False
