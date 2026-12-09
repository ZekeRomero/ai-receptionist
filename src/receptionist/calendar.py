"""Appointment book: availability and bookings, enforced in code.

The model can ask to book anything. This module decides what is allowed, so a
confused or manipulated model still cannot double-book, book outside business
hours, book in the past or book years ahead.

Storage. Appointments live in memory, or in a JSON file when a path is given.
The JSON file was kept (instead of moving to SQLite) so existing book files keep
working and an owner can still open the file and read it. To make it safe to
share:

- every booking takes a lock, re-reads the file, checks the slot, and only then
  writes, so two receptionists on one file cannot both take a slot or drop each
  other's bookings;
- the lock is a thread lock plus an exclusive lock on `<book>.lock` (`fcntl` on
  Linux and macOS, `msvcrt` on Windows; the Windows path is untested);
- the file is replaced atomically (temp file, then `os.replace`), so a crash
  mid-write leaves the previous file, never half of a new one.

File locks are advisory and do not work reliably on network file systems. This
is a single-machine store; a real deployment should put a calendar service or a
database behind this class.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
from dataclasses import asdict, dataclass, fields
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Iterator

from .config import BusinessConfig, ConfigError

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]
    try:
        import msvcrt
    except ImportError:
        msvcrt = None  # type: ignore[assignment]

MAX_NAME_CHARS = 80
MAX_PHONE_CHARS = 25
_PHONE_CHARS = re.compile(r"^\+?[\d\s().\-]+(?:\s?(?:x|ext\.?)\s?\d{1,6})?$", re.I)
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

# Why a day has (or has no) bookable times.
OPEN, CLOSED, PAST, FULL, TOO_FAR = "open", "closed", "past", "fully_booked", "too_far_ahead"


class BookingError(ValueError):
    """Raised when a booking request breaks a rule."""


class BookStoreError(ConfigError):
    """The appointment file cannot be read, is not in the expected shape, or cannot be written."""


@dataclass(frozen=True)
class Appointment:
    day: str  # ISO date
    start: str  # HH:MM
    name: str
    phone: str
    service: str = ""


def one_line(text: str) -> str:
    """Collapse newlines, tabs and runs of spaces, and drop control characters."""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())


def clean_name(value: Any, what: str = "name") -> str:
    if not isinstance(value, str):
        raise BookingError(f"a {what} is required and must be text")
    if len(value) > 10 * MAX_NAME_CHARS:
        raise BookingError(f"that {what} is too long")
    name = one_line(value)
    if not name:
        raise BookingError(f"a {what} is required")
    if len(name) > MAX_NAME_CHARS:
        raise BookingError(f"that {what} is too long (limit {MAX_NAME_CHARS} characters)")
    return name


def clean_phone(value: Any) -> str:
    """A phone number a person could be called back on, or a BookingError saying why not."""
    problem = BookingError("a valid callback phone number is required")
    if not isinstance(value, str) or len(value) > 10 * MAX_PHONE_CHARS:
        raise problem
    phone = one_line(value)
    digits = [ch for ch in phone if ch.isdigit()]
    if len(phone) > MAX_PHONE_CHARS or not _PHONE_CHARS.match(phone):
        raise problem
    if not 7 <= len(digits) <= 15 or len(set(digits)) == 1:
        raise problem
    return phone


@contextlib.contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `path` for the duration of the block."""
    handle = open(path, "a+b")
    try:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        elif msvcrt is not None:  # pragma: no cover - Windows
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        elif msvcrt is not None:  # pragma: no cover - Windows
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


class AppointmentBook:
    def __init__(self, config: BusinessConfig, path: str | Path | None = None):
        self.config = config
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._appointments: list[Appointment] = []
        if self.path:
            self._appointments = self._read()   # fail at startup, not on the first booking

    # -- storage ----------------------------------------------------------------
    def _read(self) -> list[Appointment]:
        assert self.path is not None
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except IsADirectoryError:
            raise BookStoreError(f"book file {self.path} is a folder, not a file") from None
        except (OSError, UnicodeDecodeError) as exc:
            raise BookStoreError(f"cannot read book file {self.path}: {exc}") from None
        if not text.strip():
            return []
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise BookStoreError(f"book file {self.path} is not valid JSON ({exc}); fix or "
                                 "move it aside, it has not been changed") from None
        if not isinstance(data, list):
            raise BookStoreError(f"book file {self.path} should hold a list of appointments")
        return [self._appointment(item, number) for number, item in enumerate(data, 1)]

    def _appointment(self, item: Any, number: int) -> Appointment:
        allowed = {f.name for f in fields(Appointment)}
        where = f"book file {self.path}, entry {number}"
        if not isinstance(item, dict) or not all(isinstance(v, str) for v in item.values()):
            raise BookStoreError(f"{where}: expected text fields {sorted(allowed)}")
        missing = {"day", "start", "name", "phone"} - set(item)
        extra = set(item) - allowed
        if missing or extra:
            raise BookStoreError(f"{where}: " + "; ".join(
                part for part in (f"missing {sorted(missing)}" if missing else "",
                                  f"unexpected {sorted(extra)}" if extra else "") if part))
        if not _ISO_DAY.match(item["day"]) or not _HHMM.match(item["start"]):
            raise BookStoreError(f"{where}: day must be YYYY-MM-DD and start HH:MM")
        return Appointment(**item)

    def _write(self, appointments: list[Appointment]) -> None:
        """Replace the file in one step, so readers never see a half-written book."""
        assert self.path is not None
        payload = json.dumps([asdict(a) for a in appointments], indent=2)
        handle, temp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".",
                                        suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                out.write(payload)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, self.path)
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.unlink(temp)
            raise BookStoreError(f"cannot write book file {self.path}: {exc}") from None

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[None]:
        """One booking at a time: across threads always, across processes when on disk."""
        with self._lock:
            if self.path is None:
                yield
                return
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                lock = _file_lock(self.path.with_name(self.path.name + ".lock"))
                lock.__enter__()
            except OSError as exc:
                raise BookStoreError(f"cannot lock book file {self.path}: {exc}") from None
            try:
                self._appointments = self._read()   # another process may have booked
                yield
            finally:
                lock.__exit__(None, None, None)

    def _current(self) -> list[Appointment]:
        """The appointments as of now. Reads need no lock because writes are atomic."""
        if self.path is not None:
            self._appointments = self._read()
        return self._appointments

    @property
    def appointments(self) -> list[Appointment]:
        return list(self._current())

    # -- availability -----------------------------------------------------------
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

    def last_bookable_day(self, now: datetime) -> date:
        return now.date() + timedelta(days=self.config.max_days_ahead)

    def _open(self, day: date, now: datetime, taken: set[str]) -> list[time]:
        if day > self.last_bookable_day(now):
            return []
        return [s for s in self.slots(day)
                if s.strftime("%H:%M") not in taken and datetime.combine(day, s) > now]

    def open_slots(self, day: date, now: datetime) -> list[time]:
        """Slots on a day that are free, still in the future and inside the booking horizon."""
        taken = {a.start for a in self._current() if a.day == day.isoformat()}
        return self._open(day, now, taken)

    def day_status(self, day: date, now: datetime) -> str:
        """Why a day has bookable times or none: open, closed, past, fully booked, too far."""
        if day < now.date():
            return PAST
        if day > self.last_bookable_day(now):
            return TOO_FAR
        slots = self.slots(day)
        if not slots:
            return CLOSED
        if self.open_slots(day, now):
            return OPEN
        if all(datetime.combine(day, s) <= now for s in slots):
            return PAST            # today, after the last slot has started
        return FULL

    # -- booking ----------------------------------------------------------------
    def book(self, day: date, start: time, name: str, phone: str, service: str,
             now: datetime) -> Appointment:
        name, phone = clean_name(name), clean_phone(phone)
        service = self._service(service)
        with self._exclusive():
            if datetime.combine(day, start) <= now:
                raise BookingError("that time has already passed")
            if day > self.last_bookable_day(now):
                raise BookingError(f"appointments can only be booked up to "
                                   f"{self.config.max_days_ahead} days ahead")
            if start not in self.slots(day):
                raise BookingError("that time is outside business hours or not on a slot "
                                   "boundary")
            taken = {a.start for a in self._appointments if a.day == day.isoformat()}
            if start.strftime("%H:%M") in taken:
                raise BookingError("that slot is already booked")
            appointment = Appointment(day.isoformat(), start.strftime("%H:%M"), name, phone,
                                      service)
            updated = [*self._appointments, appointment]
            if self.path is not None:
                self._write(updated)
            self._appointments = updated
            return appointment

    def _service(self, service: Any) -> str:
        """The service spelled the way the config spells it, or '' when none was given."""
        if service is None:
            return ""
        if not isinstance(service, str):
            raise BookingError("service must be text")
        wanted = one_line(service[:10 * MAX_NAME_CHARS])
        if not wanted:
            return ""
        if not self.config.services:
            if len(wanted) > MAX_NAME_CHARS:
                raise BookingError("that service name is too long")
            return wanted
        for offered in self.config.service_names():
            if offered.lower() == wanted.lower():
                return offered
        raise BookingError(f"'{wanted[:MAX_NAME_CHARS]}' is not a service we offer. Offered: "
                           + ", ".join(self.config.service_names()))
