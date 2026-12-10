"""Model backends.

A backend takes the system prompt, the conversation so far and the tool
schemas, and returns the model's next turn: some text, some tool calls, or both.

- ClaudeBackend calls the Anthropic Messages API. This is the real receptionist.
- RuleBackend is a keyword matcher with no model behind it. It exists so the
  tool layer and guardrails can be demoed and tested offline, for free, with
  repeatable results. It is not a substitute for the model: it does not read
  `escalate_when` or `never_do` from the config, so it cannot show whether a
  business's own rules are followed. Use it for demos and plumbing tests only.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Protocol

from .calendar import CLOSED, FULL, PAST, TOO_FAR
from .config import DAYS, BusinessConfig, Clock, business_now
from .prompts import DAY_NAMES, hours_text

DEFAULT_MODEL = "claude-sonnet-5-5"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ModelTurn:
    """One model response. `stop_reason` and `usage` are empty for backends that lack them."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = ""
    usage: dict[str, int] | None = None


class Backend(Protocol):
    def complete(self, system: str, messages: list[dict[str, Any]],
                 tools: list[dict[str, Any]]) -> ModelTurn: ...


class BackendUnavailable(RuntimeError):
    """The backend cannot be started as configured (missing package, missing key)."""


class ModelTurnError(RuntimeError):
    """The model answered, but the answer must not be used (truncated, refused, unknown)."""


# Stop reasons whose content is complete and safe to act on.
_COMPLETE = {"end_turn", "stop_sequence", "tool_use"}
# Statuses worth another attempt: timeout, conflict, rate limit, server errors, overloaded.
_RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}
# The SDK's network-level failures, matched by name so the SDK need not be importable.
_RETRY_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectionError", "TimeoutError"}
_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                 "cache_read_input_tokens")


def trim_history(messages: list[dict[str, Any]], max_messages: int) -> list[dict[str, Any]]:
    """The most recent part of the history that fits in `max_messages`.

    The cut is only ever made just before a caller's own words (a user message
    whose content is a string). Any other cut could leave a tool_result whose
    tool_use was dropped, which the API rejects. The current turn is always kept
    whole, even if it alone is longer than the cap.
    """
    if len(messages) <= max_messages:
        return messages
    starts = [i for i, m in enumerate(messages)
              if m["role"] == "user" and isinstance(m["content"], str)]
    if not starts:
        return messages
    fitting = [i for i in starts if len(messages) - i <= max_messages]
    return messages[fitting[0] if fitting else starts[-1]:]


def _usage(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    counts = {name: getattr(usage, name, None) for name in _USAGE_FIELDS}
    return {name: value for name, value in counts.items()
            if isinstance(value, int) and not isinstance(value, bool)}


def _header(exc: BaseException, name: str) -> str | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        return headers.get(name)
    except AttributeError:
        return None


def _is_transient(exc: BaseException) -> bool:
    """Worth retrying: the documented retryable statuses and connection failures."""
    if (_header(exc, "x-should-retry") or "").lower() == "false":
        return False
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in _RETRY_STATUSES
    return any(cls.__name__ in _RETRY_NAMES for cls in type(exc).__mro__)


class ClaudeBackend:
    """Calls Claude through the Anthropic SDK (pip install 'ai-receptionist[claude]').

    A caller is waiting on the line, so every request has a timeout and a small,
    bounded number of retries; anything still failing raises, and the agent
    hands the caller to a person. When this class builds the SDK client it turns
    the SDK's own retries off, so the retry policy here is the only one.
    """

    def __init__(self, model: str | None = None, client: Any = None, max_tokens: int = 1024,
                 *, timeout: float = 30.0, max_retries: int = 2, backoff: float = 0.5,
                 max_backoff: float = 8.0, max_history_messages: int = 40,
                 sleep: Callable[[float], None] = time.sleep):
        if client is None:
            try:
                import anthropic  # imported lazily so the package works without it
            except ImportError:
                raise BackendUnavailable(
                    "the claude backend needs the 'anthropic' package; run: "
                    "pip install 'ai-receptionist[claude]'") from None
            client = anthropic.Anthropic(max_retries=0, timeout=timeout)
        self.client = client
        self.model = model or os.environ.get("RECEPTIONIST_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.max_history_messages = max_history_messages
        self._sleep = sleep

    def complete(self, system, messages, tools) -> ModelTurn:
        response = self._create(
            model=self.model, max_tokens=self.max_tokens, system=system,
            messages=trim_history(messages, self.max_history_messages), tools=tools,
            timeout=self.timeout,
        )
        return self._turn(response)

    def _create(self, **request: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.messages.create(**request)
            except Exception as exc:
                if attempt == self.max_retries or not _is_transient(exc):
                    raise
                self._sleep(self._delay(exc, attempt))
        raise AssertionError("unreachable")  # the loop always returns or raises

    def _delay(self, exc: BaseException, attempt: int) -> float:
        """Exponential backoff, or the server's retry-after; never above max_backoff."""
        delay = self.backoff * 2 ** attempt
        try:
            delay = float(_header(exc, "retry-after") or delay)
        except ValueError:
            pass
        return min(max(delay, 0.0), self.max_backoff)

    @staticmethod
    def _turn(response: Any) -> ModelTurn:
        """Turn an API response into a ModelTurn, refusing any that is not complete.

        A missing stop_reason (older stand-in clients) is accepted as complete.
        """
        stop = getattr(response, "stop_reason", None) or ""
        if stop and stop not in _COMPLETE:
            # max_tokens may have cut a tool call's arguments short; refusal and
            # anything unknown leave nothing a caller should hear. Fail safe.
            raise ModelTurnError(f"unusable model turn (stop_reason={stop})")
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = tuple(
            ToolCall(b.id, b.name, dict(b.input))
            for b in response.content if b.type == "tool_use"
        )
        if stop == "tool_use" and not calls:
            raise ModelTurnError("stop_reason=tool_use but no tool call in the response")
        return ModelTurn(text.strip(), calls, stop, _usage(response))


# --------------------------------------------------------------------------
# Offline rule backend
# --------------------------------------------------------------------------

_PHONE = re.compile(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_TIME_12 = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", re.I)
_TIME_24 = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_ISO = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_BOOK = re.compile(r"\b(book|appointment|schedule|come in|bring (it|my)|reserve)\b", re.I)
_MESSAGE = re.compile(r"leave a message|take a message|call me back|give me a call", re.I)
_CANCEL = re.compile(r"\b(never\s?mind|forget (it|that|about it)|cancel (it|that)|"
                     r"no thanks?|not anymore|changed my mind)\b", re.I)

# Escalation. These are fixed patterns; the owner's `escalate_when` lines are not read.
_PERSON = r"(?:manager|supervisor|owner|human|person|someone|somebody|representative|operator)"
_WANTS_PERSON = re.compile(
    rf"\b(?:speak|talk)\w*\s+(?:to|with)\s+(?:(?:a|an|the|your|some)\s+)?"
    rf"(?:(?:real|live|actual)\s+)?{_PERSON}\b"
    rf"|\b(?:get|give|put|find)\s+me\s+(?:(?:on\s+with|through\s+to|to)\s+)?"
    rf"(?:a|an|the|your)\s+(?:(?:real|live|actual)\s+)?{_PERSON}\b"
    r"|\b(?:want|need|like|asking\s+for|ask\s+for|demand)\s+(?:to\s+see\s+)?"
    r"(?:a|an|the|your)\s+(?:manager|supervisor|owner)\b"
    r"|\b(?:is|are)\s+(?:there\s+)?(?:a|the|your)\s+(?:manager|supervisor|owner)\b"
    r"|\b(?:manager|supervisor)\b[,\s]+(?:please|now)\b"
    r"|\b(?:real|live|actual)\s+(?:person|human)\b", re.I)
_DISPUTE = re.compile(
    r"\b(?:refund(?:s|ed)?|money\s+back|chargeback|overcharg\w+|lawyer|attorney|sue|suing|"
    r"lawsuit|complain\w*)\b", re.I)
_EMERGENCY = re.compile(
    r"\bemergenc(?:y|ies)\b|\bon\s+fire\b|\bsmok(?:e|ing)\b|\bgas\s+leak|"
    r"\bleaking\s+(?:gas|fuel)\b|\bcan(?:'|no)?t\s+stop\b|\bwon'?t\s+stop\b|"
    r"\bsevere\s+pain\b|\bbleeding\b"
    r"|\b(?:brakes?|steering|engine|tires?|wheels?)\b[^.?!]*\b(?:fail(?:ed|ing)?|"
    r"went\s+out|gave\s+out|(?:not|aren'?t|isn'?t|stopped)\s+working|blew(?:\s+out)?|"
    r"fell\s+off|locked\s+up)\b", re.I)

# Names. "my name is" is trusted in any case; "I'm ..." is only trusted when what
# follows is capitalised, or comes with a phone number and is not an ordinary word.
_NAME_WORD = r"[A-Za-z][A-Za-z'’\-]*"
_NAME_TAIL = rf"\s+({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,3}})"
_NAME_STRONG = re.compile(r"\b(?:my name is|my name's|the name is|name is|name's)" + _NAME_TAIL,
                          re.I)
_NAME_WEAK = re.compile(r"\b(?:this is|i'm|i am)" + _NAME_TAIL, re.I)
_NAME_STOP = {"and", "at", "my", "on", "from", "calling", "the", "a", "number", "phone",
              "here", "with", "for", "i", "is", "in", "please", "again", "speaking", "it's",
              "its", "you", "can", "reach", "me", "about"}
_NOT_NAMES = {"not", "sure", "just", "so", "looking", "calling", "trying", "going",
              "wondering", "interested", "having", "here", "still", "also", "really", "very",
              "a", "an", "the", "ridiculous", "sorry", "afraid", "happy", "upset", "angry",
              "in", "on", "at", "ok", "okay", "fine", "good", "done", "late", "available",
              "free", "busy", "back", "ready", "unable", "able", "interested", "new", "your",
              "my", "it", "that", "what", "how", "why", "getting", "being", "returning"}


def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]


def _find_day(text: str, today: date) -> tuple[date, bool] | None:
    """The day a line names, and whether it was named as a weekday ('Friday')."""
    lowered = text.lower()
    if m := _ISO.search(text):
        try:
            return date.fromisoformat(m.group(1)), False
        except ValueError:
            return None
    if re.search(r"\btomorrow\b", lowered):
        return today + timedelta(days=1), False
    if re.search(r"\btoday\b", lowered):
        return today, False
    for index, day in enumerate(DAYS):
        if re.search(rf"\b{DAY_NAMES[day].lower()}\b", lowered):
            return today + timedelta(days=(index - today.weekday()) % 7), True
    return None


def _find_time(text: str) -> str | None:
    text = _PHONE.sub(" ", text)
    if (m := _TIME_12.search(text)) and 1 <= int(m.group(1)) <= 12:
        hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return f"{hour:02d}:{int(m.group(2) or 0):02d}"
    if m := _TIME_24.search(text):
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    return None


def _find_phone(text: str) -> str | None:
    return m.group(0) if (m := _PHONE.search(text)) else None


def _tidy_name(words: list[str]) -> str:
    def tidy(word: str) -> str:
        if word != word.lower():
            return word                      # the caller's own capitals: O'Neil, McKay
        return re.sub(r"(^|['’\-])([a-z])", lambda m: m.group(1) + m.group(2).upper(), word)
    return " ".join(tidy(word) for word in words)


def _find_name(text: str) -> str | None:
    strong = _NAME_STRONG.search(text)
    match = strong or _NAME_WEAK.search(text)
    if not match:
        return None
    words: list[str] = []
    for word in match.group(1).split():
        word = word.strip("'’-")
        if not word or word.lower() in _NAME_STOP or len(words) == 3:
            break
        words.append(word)
    if not words:
        return None
    if not strong:
        capitalised = [w for w in words if w[0].isupper()]
        if capitalised and words[0][0].isupper():
            words = words[:len(capitalised)] if capitalised == words[:len(capitalised)] \
                else [words[0]]
        elif _find_phone(text) is None or any(w.lower() in _NOT_NAMES for w in words):
            return None
    return _tidy_name(words)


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
    """A keyword matcher that stands in for the model, offline and for free.

    For demos and plumbing tests only. It does not read `escalate_when` or
    `never_do`: hand-offs are triggered by a fixed list of phrases (asking for a
    person, refunds and complaints, a few emergency phrasings) and no never-do
    limit is enforced, so a run against this backend says nothing about whether
    the owner's rules are followed. It also keeps the state of one conversation,
    so use one instance per caller.
    """

    config: BusinessConfig
    clock: Clock | None = None
    _counter: int = field(default=0, repr=False)
    _flow: str | None = field(default=None, repr=False)   # "booking", "message" or None
    _since: int = field(default=0, repr=False)            # caller line the flow started on

    def _now(self) -> datetime:
        return business_now(self.config, self.clock)

    def _call(self, tool: str, /, **args: Any) -> ModelTurn:
        self._counter += 1
        return ModelTurn(tool_calls=(ToolCall(f"rule_{self._counter}", tool, args),))

    def complete(self, system, messages, tools) -> ModelTurn:
        texts = _user_texts(messages)
        if isinstance(messages[-1]["content"], list):  # tool results came back
            return self._after_tool(messages, texts)
        return self._after_user(texts)

    # -- caller said something ------------------------------------------------
    def _after_user(self, texts: list[str]) -> ModelTurn:
        text = texts[-1]
        lowered = text.lower()

        if _WANTS_PERSON.search(text) or _DISPUTE.search(text) or _EMERGENCY.search(text):
            return self._call("transfer_to_human", reason=" ".join(text.split())[:200])
        if self._flow and _CANCEL.search(text):
            self._end_flow(texts)
            return ModelTurn("No problem. Is there anything else I can help with?")

        if _MESSAGE.search(text):
            self._start("message", texts)
            return self._message_step(texts)
        if _BOOK.search(text):
            if not self.config.booking_enabled:
                self._start("message", texts)
                return ModelTurn("We don't take bookings here, but I can take a message "
                                 "for the team. What's your name and the best number to "
                                 "reach you?")
            self._start("booking", texts)
            return self._booking_step(texts)
        if self._flow and self._advances(text):
            return self._booking_step(texts) if self._flow == "booking" \
                else self._message_step(texts)

        # Not part of a flow: a question about the business gets its answer even while
        # a booking or a message is half finished.
        if (fact := self._fact(lowered)) is not None:
            return ModelTurn(fact)
        if self._flow:
            return ModelTurn(f"I'm not sure about that one. {self._still_need(texts)} "
                             "Or say 'never mind' and I'll drop it.")
        return ModelTurn("I'm not sure about that one. I can share our hours and services, "
                         + ("book an appointment, " if self.config.booking_enabled else "")
                         + "or take a message for the team.")

    def _fact(self, lowered: str) -> str | None:
        if re.search(r"\b(hours?|open|close|closing)\b", lowered):
            return "Our hours are:\n" + hours_text(self.config)
        if re.search(r"\b(address|where|located|location|directions)\b", lowered):
            return (f"We're at {self.config.address}." if self.config.address
                    else "I don't have our address on hand. Can I take a message?")
        if re.search(r"\b(price|cost|how much|services?)\b|what do you (do|offer)", lowered):
            for service in self.config.services:
                if service.name.lower() in lowered:
                    return f"{service.name}: {service.price or 'please call for pricing'}."
            listing = "; ".join(f"{s.name} ({s.price})" if s.price else s.name
                                for s in self.config.services)
            return (f"Here's what we offer: {listing}." if listing
                    else "I don't have a price list. Can I take a message?")
        asked = _content_words(lowered)
        for question, answer in self.config.faq:
            topic = _content_words(question.lower())
            if topic and len(topic & asked) / len(topic) >= 0.5:
                return answer
        return None

    # -- flows ------------------------------------------------------------------
    def _start(self, flow: str, texts: list[str]) -> None:
        if self._flow != flow:
            self._flow, self._since = flow, len(texts) - 1

    def _end_flow(self, texts: list[str]) -> None:
        self._flow, self._since = None, len(texts)

    def _advances(self, text: str) -> bool:
        """True if a line gives the pending flow something it is waiting for."""
        contact = _find_phone(text) is not None or _find_name(text) is not None
        if self._flow == "message":
            return contact
        return contact or _find_time(text) is not None \
            or _find_day(text, self._now().date()) is not None

    def _still_need(self, texts: list[str]) -> str:
        if self._flow == "message":
            return "For the message I still need your name and a callback number."
        details = self._details(texts)
        missing = ("a day" if details["day"] is None else "a time" if details["time"] is None
                   else "your name and a callback number")
        return f"To book I still need {missing}."

    def _booking_step(self, texts: list[str]) -> ModelTurn:
        details = self._details(texts)
        if details["day"] is None:
            return ModelTurn("Sure, I can get you on the schedule. What day works for you?")
        return self._call("check_availability", date=details["day"].isoformat())

    def _message_step(self, texts: list[str]) -> ModelTurn:
        details = self._details(texts)
        name, phone = details["name"], details["phone"]
        if name and phone:
            flow_texts = texts[self._since:]
            body = next((t for t in reversed(flow_texts) if _MESSAGE.search(t)), flow_texts[0])
            return self._call("take_message", name=name, phone=phone, message=body,
                              urgent=False)
        if name:
            return ModelTurn(f"Thanks, {name}. What's the best number to reach you?")
        if phone:
            return ModelTurn("Got the number. And your name?")
        return ModelTurn("Happy to take a message. What's your name and the best "
                         "number to reach you?")

    # -- a tool just ran --------------------------------------------------------
    def _after_tool(self, messages, texts) -> ModelTurn:
        call = next(b for b in messages[-2]["content"] if b["type"] == "tool_use")
        result = json.loads(messages[-1]["content"][0]["content"])
        details = self._details(texts)

        if "error" in result:
            if call["name"] == "take_message" or re.search(r"\b(name|phone)\b",
                                                          result["error"]):
                return ModelTurn(f"Sorry, I couldn't save that: {result['error']}. Could "
                                 "you give me your name and number again?")
            return ModelTurn(f"Sorry, that didn't work: {result['error']}. "
                             "Would another time work?")
        if call["name"] == "take_message":
            self._end_flow(texts)
            return ModelTurn("Got it. I've passed your message to the team and someone "
                             "will call you back.")
        if call["name"] == "book_appointment":
            self._end_flow(texts)
            day = date.fromisoformat(result["date"])
            return ModelTurn(f"You're booked for {day:%A, %B %d} at {_pretty(result['time'])}, "
                             f"{result['name']}. See you then.")
        # check_availability
        day = date.fromisoformat(result["date"])
        slots = result["open_slots"]
        if not slots:
            another = "Is there another day that works?"
            if result["status"] == PAST and day == self._now().date():
                return ModelTurn(f"There are no more times left today. {another}")
            reason = {
                CLOSED: f"We're closed on {day:%A, %B %d}.",
                PAST: f"{day:%A, %B %d} has already passed.",
                TOO_FAR: f"We only book up to {self.config.max_days_ahead} days ahead, and "
                         f"{day:%A, %B %d} is past that.",
                FULL: f"We're fully booked on {day:%A, %B %d}.",
            }[result["status"]]
            return ModelTurn(f"{reason} {another}")
        wanted = details["time"]
        if wanted and wanted in slots:
            if details["name"] and details["phone"]:
                return self._call("book_appointment", date=result["date"], time=wanted,
                                  name=details["name"], phone=details["phone"],
                                  service=details["service"])
            ask = ("What's a good callback number?" if details["name"]
                   else "And your name?" if details["phone"]
                   else "What's your name and a good callback number?")
            return ModelTurn(f"{_pretty(wanted)} on {day:%A} is open. {ask}")
        prefix = f"{_pretty(wanted)} isn't available. " if wanted else ""
        return ModelTurn(prefix + f"On {day:%A, %B %d} I have "
                         + ", ".join(_pretty(s) for s in slots) + ". Which works best?")

    # -- helpers --------------------------------------------------------------
    def _details(self, texts: list[str]) -> dict[str, Any]:
        """What the caller has told us. Day, time and service come from the current
        flow only; a name and number given earlier in the call still count."""
        now = self._now()
        flow_texts = texts[self._since:]
        wanted_time = _latest(flow_texts, _find_time)
        found = _latest(flow_texts, lambda t: _find_day(t, now.date()))
        day = None
        if found is not None:
            day, by_weekday = found
            if by_weekday and day == now.date() and self._too_late_today(now, wanted_time):
                day += timedelta(days=7)     # "Friday", said on Friday evening: next week
        service = _latest(flow_texts, lambda t: next(
            (s.name for s in self.config.services if s.name.lower() in t.lower()), None))
        return {"day": day, "time": wanted_time, "name": _latest(texts, _find_name),
                "phone": _latest(texts, _find_phone), "service": service or ""}

    def _too_late_today(self, now: datetime, wanted_time: str | None) -> bool:
        if wanted_time:
            hour, minute = map(int, wanted_time.split(":"))
            return now.replace(hour=hour, minute=minute, second=0, microsecond=0) <= now
        span = self.config.hours_for(now.weekday())
        return span is not None and now.time() >= span[1]
