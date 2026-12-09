"""The tools the receptionist can use, and the code that runs them.

Tool schemas are in the format the Anthropic Messages API expects. Every tool
returns a plain dict. `Toolbox.run` never raises: arguments are checked against
the tool's schema before the tool runs, rule violations come back as
{"error": "..."} so the model can recover in conversation, and anything
unexpected is caught and reported the same way.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any

from .calendar import (CLOSED, FULL, OPEN, PAST, TOO_FAR, AppointmentBook, BookingError,
                       clean_name, clean_phone, one_line)
from .config import BusinessConfig, Clock, business_now, business_now_aware

MAX_MESSAGE_CHARS = 1000
MAX_REASON_CHARS = 300
NO_BOOKINGS = ("this business does not take bookings; offer to take a message for the "
               "team instead")
BOOKING_TOOLS = frozenset({"check_availability", "book_appointment"})
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_JSON_TYPES: dict[str, type] = {"string": str, "boolean": bool}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_availability",
        "description": "List the open appointment times on a given date. "
        "Always call this before offering or booking a time. 'status' says why a day "
        "has no times: closed, past, fully_booked or too_far_ahead.",
        "input_schema": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "Date as YYYY-MM-DD"}},
            "required": ["date"],
        },
    },
    {
        "name": "book_appointment",
        "description": "Book an appointment. Only call after the caller has confirmed "
        "the date and time and given their name and a callback number.",
        "input_schema": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
                "time": {"type": "string", "description": "24-hour start time as HH:MM"},
                "name": {"type": "string"},
                "phone": {"type": "string"},
                "service": {"type": "string", "description": "Service name, if known"},
            },
            "required": ["date", "time", "name", "phone"],
        },
    },
    {
        "name": "take_message",
        "description": "Leave a message for the staff when you cannot answer or the "
        "caller asks for a call back.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "phone": {"type": "string"},
                "message": {"type": "string"},
                "urgent": {"type": "boolean"},
            },
            "required": ["name", "phone", "message"],
        },
    },
    {
        "name": "transfer_to_human",
        "description": "Hand the conversation to a person. Use for emergencies, upset "
        "callers, billing disputes, or any situation in the escalation rules. The "
        "conversation ends for you once this succeeds.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]
_SCHEMAS = {tool["name"]: tool["input_schema"] for tool in TOOLS}


def tools_for(config: BusinessConfig) -> list[dict[str, Any]]:
    """The tools to register with the model for this business."""
    if config.booking_enabled:
        return TOOLS
    return [tool for tool in TOOLS if tool["name"] not in BOOKING_TOOLS]


def _argument_problem(name: str, args: Any) -> str | None:
    """What is wrong with `args` for tool `name`, judged against its schema, if anything."""
    if not isinstance(args, dict):
        return f"expected named arguments, got {type(args).__name__}"
    schema = _SCHEMAS[name]
    properties = schema["properties"]
    unknown = sorted(str(key) for key in args if key not in properties)
    if unknown:
        return f"unexpected argument(s): {', '.join(unknown)}"
    missing = [key for key in schema["required"] if key not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    for key, value in args.items():
        wanted = properties[key]["type"]
        if not isinstance(value, _JSON_TYPES[wanted]):
            return f"'{key}' must be a {wanted}, got {type(value).__name__}"
    return None


@dataclass
class Toolbox:
    """Runs tool calls against the appointment book and records what happened.

    One Toolbox serves one conversation: it holds that call's messages and
    transfers, and counts its bookings against the per-conversation cap.
    """

    config: BusinessConfig
    book: AppointmentBook
    clock: Clock | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    transfers: list[str] = field(default_factory=list)
    bookings: list[dict[str, Any]] = field(default_factory=list)

    def now(self) -> datetime:
        return business_now(self.config, self.clock)

    def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run one tool call. Always returns a dict; never raises."""
        try:
            if not isinstance(name, str) or name not in _SCHEMAS:
                return {"error": f"unknown tool: {name}"}
            if name == "transfer_to_human":
                # A hand-off is the safe exit, so it is never refused over its arguments.
                reason = args.get("reason") if isinstance(args, dict) else args
                return self._transfer_to_human(reason)
            if name in BOOKING_TOOLS and not self.config.booking_enabled:
                return {"error": NO_BOOKINGS}
            problem = _argument_problem(name, args)
            if problem:
                return {"error": f"bad arguments for {name}: {problem}"}
            return getattr(self, f"_{name}")(**args)
        except (BookingError, ValueError) as exc:
            return {"error": str(exc)}
        except Exception as exc:  # a tool bug must not take the call down with it
            return {"error": f"{name} failed unexpectedly ({type(exc).__name__}); "
                             "offer to take a message or hand off"}

    @staticmethod
    def _day(value: str) -> date:
        try:
            if not _DATE.match(value):
                raise ValueError
            return date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"date must be YYYY-MM-DD, got {value[:40]!r}") from None

    @staticmethod
    def _time(value: str) -> time:
        match = _TIME.match(value)
        if not match:
            raise ValueError(f"time must be HH:MM in 24-hour form, such as 09:00 or 14:30; "
                             f"got {value[:40]!r}")
        return time(int(match[1]), int(match[2]))

    def _check_availability(self, date: str) -> dict[str, Any]:
        day, now = self._day(date), self.now()
        status = self.book.day_status(day, now)
        slots = self.book.open_slots(day, now) if status == OPEN else []
        detail = {
            OPEN: "times are available",
            CLOSED: f"the business is closed on {day:%A}s",
            PAST: ("there are no more appointment times today" if day == now.date()
                   else "that date has already passed"),
            FULL: "every time that day is already booked",
            TOO_FAR: f"appointments can only be booked up to {self.config.max_days_ahead} "
                     "days ahead",
        }[status]
        return {
            "date": day.isoformat(),
            "weekday": day.strftime("%A"),
            "status": status,
            "detail": detail,
            "closed": status == CLOSED,
            "open_slots": [s.strftime("%H:%M") for s in slots],
        }

    def _book_appointment(self, date: str, time: str, name: str, phone: str,
                          service: str = "") -> dict[str, Any]:
        limit = self.config.max_bookings_per_conversation
        if len(self.bookings) >= limit:
            raise BookingError(f"this conversation has already booked {limit} appointments, "
                               "which is the limit; take a message or hand off for more")
        appt = self.book.book(self._day(date), self._time(time), name, phone, service,
                              self.now())
        booked = {"booked": True, "date": appt.day, "time": appt.start, "name": appt.name,
                  "service": appt.service}
        self.bookings.append(booked)
        return booked

    def _take_message(self, name: str, phone: str, message: str,
                      urgent: bool = False) -> dict[str, Any]:
        if len(message) > 10 * MAX_MESSAGE_CHARS:
            raise ValueError("message is too long; summarise it in a few sentences")
        message = one_line(message)
        if not message:
            raise ValueError("message cannot be empty")
        name, phone = clean_name(name), clean_phone(phone)
        if len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message is too long (limit {MAX_MESSAGE_CHARS} characters); "
                             "summarise it in a few sentences")
        self.messages.append({
            "name": name, "phone": phone, "message": message, "urgent": urgent,
            "at": business_now_aware(self.config, self.clock).isoformat(),
        })
        return {"saved": True}

    def _transfer_to_human(self, reason: Any) -> dict[str, Any]:
        text = one_line(reason)[:MAX_REASON_CHARS] if isinstance(reason, str) else ""
        self.transfers.append(text or "no reason given")
        return {"transferring": True, "fallback_phone": self.config.phone}
