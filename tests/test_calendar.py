from datetime import date, datetime, time

import pytest

from receptionist import AppointmentBook
from receptionist.calendar import BookingError

from conftest import NOW

THU = date(2026, 12, 10)


def test_slots_follow_business_hours(book):
    slots = book.slots(THU)
    assert slots[0] == time(8) and slots[-1] == time(16) and len(slots) == 9
    assert book.slots(date(2026, 12, 12)) == []  # Saturday


def test_friday_closes_an_hour_early(book):
    assert book.slots(date(2026, 12, 11))[-1] == time(15)


def test_booking_removes_the_slot(book):
    book.book(THU, time(10), "Dana Lee", "303-555-0199", "Oil change", NOW)
    assert time(10) not in book.open_slots(THU, NOW)


@pytest.mark.parametrize("day, start, name, phone, service, message", [
    (THU, time(10), "", "303-555-0199", "", "name is required"),
    (THU, time(10), "Dana", "12", "", "phone"),
    (THU, time(10), "Dana", "303-555-0199", "Engine swap", "not a service"),
    (THU, time(19), "Dana", "303-555-0199", "", "outside business hours"),
    (THU, time(10, 30), "Dana", "303-555-0199", "", "slot boundary"),
    (date(2026, 12, 12), time(10), "Dana", "303-555-0199", "", "outside business hours"),
    (date(2026, 12, 7), time(10), "Dana", "303-555-0199", "", "already passed"),
])
def test_bookings_that_break_a_rule_are_refused(book, day, start, name, phone, service, message):
    with pytest.raises(BookingError, match=message):
        book.book(day, start, name, phone, service, NOW)
    assert book.appointments == []


def test_no_double_booking(book):
    book.book(THU, time(10), "Dana Lee", "303-555-0199", "", NOW)
    with pytest.raises(BookingError, match="already booked"):
        book.book(THU, time(10), "Sam Ortiz", "720-555-0110", "", NOW)
    assert len(book.appointments) == 1


def test_earlier_slots_today_are_not_offered(book):
    today = NOW.date()
    assert book.open_slots(today, NOW)[0] == time(10)  # it's 9:30


def test_appointments_persist_to_disk(config, tmp_path):
    path = tmp_path / "data" / "book.json"
    AppointmentBook(config, path).book(THU, time(10), "Dana Lee", "303-555-0199", "", NOW)
    reloaded = AppointmentBook(config, path)
    assert [a.name for a in reloaded.appointments] == ["Dana Lee"]
    assert time(10) not in reloaded.open_slots(THU, NOW)
