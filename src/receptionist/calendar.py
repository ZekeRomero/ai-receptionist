"""Appointment book: availability and bookings, enforced in code.

The model can ask to book anything. This module decides what is allowed, so a
confused or manipulated model still cannot double-book, book outside business
hours, or book in the past.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from .config import BusinessConfig


class BookingError(ValueError):
    """Raised when a booking request breaks a rule."""


@dataclass(frozen=True)
class Appointment:
    day: str  # ISO date
    start: str  # HH:MM
    name: str
    phone: str
    service: str = ""


class AppointmentBook:
    def __init__(self, config: BusinessConfig, path: str | Path | None = None):
        self.config = config
        self.path = Path(path) if path else None
        self._appointments: list[Appointment] = []
        if self.path and self.path.exists():
            self._appointments = [Appointment(**a) for a in json.loads(self.path.read_text())]

    @property
    def appointments(self) -> list[Appointment]:
        return list(self._appointments)

    def slots(self, day: date) -> list[time]:
        """Every slot the business offers on a day, booked or not."""
        span = self.config.hours_for(day.weekday())
        if span is None:
            return []
        opens, closes = span
        step = timedelta(minutes=self.config.slot_minutes)
        cursor = datetime.combine(day, opens)
        end = datetime.combine(day, closes)
        out = []
        while cursor + step <= end:
            out.append(cursor.time())
            cursor += step
        return out

    def open_slots(self, day: date, now: datetime) -> list[time]:
        """Slots on a day that are free and still in the future."""
        taken = {a.start for a in self._appointments if a.day == day.isoformat()}
        return [
            s for s in self.slots(day)
            if s.strftime("%H:%M") not in taken and datetime.combine(day, s) > now
        ]

    def book(self, day: date, start: time, name: str, phone: str, service: str,
             now: datetime) -> Appointment:
        name, phone = name.strip(), phone.strip()
        if not name:
            raise BookingError("a name is required to book")
        if sum(ch.isdigit() for ch in phone) < 7:
            raise BookingError("a valid callback phone number is required to book")
        if service and self.config.services and service.lower() not in (
            s.lower() for s in self.config.service_names()
        ):
            raise BookingError(
                f"'{service}' is not a service we offer. Offered: "
                + ", ".join(self.config.service_names())
            )
        if datetime.combine(day, start) <= now:
            raise BookingError("that time has already passed")
        if start not in self.slots(day):
            raise BookingError("that time is outside business hours or not on a slot boundary")
        if start not in self.open_slots(day, now):
            raise BookingError("that slot is already booked")
        appointment = Appointment(day.isoformat(), start.strftime("%H:%M"), name, phone, service)
        self._appointments.append(appointment)
        self._save()
        return appointment

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(a) for a in self._appointments], indent=2))
