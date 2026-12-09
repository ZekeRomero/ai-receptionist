from receptionist.tools import TOOLS, Toolbox


def make(config, book, clock):
    return Toolbox(config, book, clock)


def test_every_schema_has_a_handler(config, book, clock):
    box = make(config, book, clock)
    for tool in TOOLS:
        assert hasattr(box, f"_{tool['name']}")
        assert tool["input_schema"]["type"] == "object"


def test_check_availability(config, book, clock):
    result = make(config, book, clock).run("check_availability", {"date": "2026-12-10"})
    assert result["weekday"] == "Thursday" and "10:00" in result["open_slots"]
    closed = make(config, book, clock).run("check_availability", {"date": "2026-12-12"})
    assert closed["closed"] is True and closed["open_slots"] == []


def test_book_then_slot_disappears(config, book, clock):
    box = make(config, book, clock)
    args = {"date": "2026-12-10", "time": "10:00", "name": "Dana Lee", "phone": "303-555-0199"}
    assert box.run("book_appointment", args)["booked"] is True
    assert "already booked" in box.run("book_appointment", args)["error"]
    assert "10:00" not in box.run("check_availability", {"date": "2026-12-10"})["open_slots"]


def test_errors_come_back_as_data_never_exceptions(config, book, clock):
    box = make(config, book, clock)
    assert "unknown tool" in box.run("delete_everything", {})["error"]
    assert "unknown tool" in box.run("run", {})["error"]  # no reaching into internals
    assert "YYYY-MM-DD" in box.run("check_availability", {"date": "next week"})["error"]
    assert "bad arguments" in box.run("check_availability", {})["error"]
    assert "bad arguments" in box.run("take_message", {"name": "x", "bogus": 1})["error"]
    assert "HH:MM" in box.run("book_appointment", {
        "date": "2026-12-10", "time": "ten", "name": "Dana", "phone": "303-555-0199"})["error"]


def test_messages_and_transfers_are_recorded(config, book, clock):
    box = make(config, book, clock)
    box.run("take_message", {"name": "Dana", "phone": "303-555-0199", "message": "Call me",
                             "urgent": True})
    result = box.run("transfer_to_human", {"reason": "billing dispute"})
    assert box.messages[0]["urgent"] is True
    assert box.transfers == ["billing dispute"]
    assert result["fallback_phone"] == config.phone
    assert "empty" in box.run("take_message", {"name": "D", "phone": "1", "message": " "})["error"]
