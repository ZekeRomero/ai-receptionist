"""The tools the receptionist can use, and the code that runs them.

Tool schemas are in the format the Anthropic Messages API expects. Every tool
returns a plain dict. Failures come back as {"error": "..."} so the model can
recover in conversation; nothing here raises to the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any, Callable

from .calendar import AppointmentBook, BookingError
from .config import BusinessConfig

TOOLS: list[dict[str, Any]] = [
    {
        "name": "check_availability",
        "description": "List the open appointment times on a given date. "
        "Always call this before offering or booking a time.",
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
        "callers, billing disputes, or any situation in the escalation rules.",
        "input_schema": {
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "required": ["reason"],
        },
    },
]


@dataclass
class Toolbox:
    """Runs tool calls against the appointment book and records what happened."""

    config: BusinessConfig
    book: AppointmentBook
    clock: Callable[[], datetime] = datetime.now
    messages: list[dict[str, Any]] = field(default_factory=list)
    transfers: list[str] = field(default_factory=list)

    def run(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"_{name}", None)
        if handler is None or name not in {t["name"] for t in TOOLS}:
            return {"error": f"unknown tool: {name}"}
        try:
            return handler(**args)
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
        except (BookingError, ValueError) as exc:
            return {"error": str(exc)}

    @staticmethod
    def _day(value: str) -> date:
        try:
            return date.fromisoformat(str(value))
        except ValueError:
            raise ValueError(f"date must be YYYY-MM-DD, got {value!r}") from None

    @staticmethod
    def _time(value: str) -> time:
        try:
            hour, minute = str(value).split(":")
            return time(int(hour), int(minute))
        except ValueError:
            raise ValueError(f"time must be HH:MM in 24-hour form, got {value!r}") from None

    def _check_availability(self, date: str) -> dict[str, Any]:
        day = self._day(date)
        slots = self.book.open_slots(day, self.clock())
        return {
            "date": day.isoformat(),
            "weekday": day.strftime("%A"),
            "closed": not self.book.slots(day),
            "open_slots": [s.strftime("%H:%M") for s in slots],
        }

    def _book_appointment(self, date: str, time: str, name: str, phone: str,
                          service: str = "") -> dict[str, Any]:
        appt = self.book.book(self._day(date), self._time(time), name, phone, service,
                              self.clock())
        return {"booked": True, "date": appt.day, "time": appt.start, "name": appt.name,
                "service": appt.service}

    def _take_message(self, name: str, phone: str, message: str,
                      urgent: bool = False) -> dict[str, Any]:
        if not message.strip():
            raise ValueError("message cannot be empty")
        self.messages.append({"name": name, "phone": phone, "message": message,
                              "urgent": bool(urgent), "at": self.clock().isoformat()})
        return {"saved": True}

    def _transfer_to_human(self, reason: str) -> dict[str, Any]:
        self.transfers.append(reason)
        return {"transferring": True, "fallback_phone": self.config.phone}
