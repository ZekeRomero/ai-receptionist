"""One test (or a small group) per reviewed bug. The number in each test name is
the bug's number in the review, so a failure points straight at the report."""
import json
import os
import subprocess
import sys
import threading
import time as time_module
from datetime import date, datetime, time, timedelta, timezone

import pytest

from receptionist import AppointmentBook, ConfigError, Receptionist, RuleBackend, load_config
from receptionist.backends import ModelTurn, ToolCall
from receptionist.calendar import BookingError, BookStoreError
from receptionist.cli import main
from receptionist.config import parse_config
from receptionist.tools import TOOLS, Toolbox

from conftest import EXAMPLE, NOW

THU = date(2026, 12, 10)
GOOD = {"date": "2026-12-10", "time": "10:00", "name": "Dana Lee", "phone": "303-555-0199"}
BASE = {"name": "Shop", "phone": "303-555-0142", "hours": {"mon": ["08:00", "17:00"]}}


class Scripted:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, system, messages, tools):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages],
                           "tools": tools})
        return self.turns.pop(0)


def calls(*pairs):
    return ModelTurn(tool_calls=tuple(ToolCall(f"t{n}", tool, args)
                                      for n, (tool, args) in enumerate(pairs)))


def rules(config, clock, **kwargs):
    return Receptionist(config, RuleBackend(config, clock), clock=clock, **kwargs)


def config_with(**changes):
    import yaml
    raw = yaml.safe_load(EXAMPLE.read_text())
    raw.update(changes)
    return parse_config(raw)


# -- 1. non-string tool arguments ---------------------------------------------

@pytest.mark.parametrize("tool, args", [
    ("book_appointment", {**GOOD, "name": 123}),
    ("book_appointment", {**GOOD, "phone": 3035550199}),
    ("book_appointment", {**GOOD, "service": 5}),
    ("book_appointment", {**GOOD, "date": 20261210}),
    ("book_appointment", {**GOOD, "time": None}),
    ("take_message", {"name": "Dana", "phone": "303-555-0199", "message": None}),
    ("take_message", {"name": ["Dana"], "phone": "303-555-0199", "message": "Hi"}),
    ("check_availability", {"date": {"day": 1}}),
])
def test_bug01_wrong_typed_tool_args_are_errors_not_crashes(config, book, clock, tool, args):
    box = Toolbox(config, book, clock)
    result = box.run(tool, args)
    assert "bad arguments" in result["error"]
    assert book.appointments == [] and box.messages == []


@pytest.mark.parametrize("args", [None, "date=2026-12-10", ["2026-12-10"], 7])
def test_bug01_arguments_that_are_not_a_mapping_are_errors(config, book, clock, args):
    assert "bad arguments" in Toolbox(config, book, clock).run("check_availability",
                                                              args)["error"]


def test_bug01_an_unexpected_failure_inside_a_tool_is_caught(config, book, clock, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(book, "book", boom)
    result = Toolbox(config, book, clock).run("book_appointment", GOOD)
    assert "error" in result and "RuntimeError" in result["error"]


# -- 2. a business that does not take bookings ----------------------------------

def test_bug02_booking_tools_are_not_offered_when_booking_is_off(clock):
    from receptionist.tools import tools_for
    config = config_with(booking_enabled=False)
    assert {t["name"] for t in tools_for(config)} == {"take_message", "transfer_to_human"}
    assert len(tools_for(config_with())) == len(TOOLS)
    backend = Scripted(ModelTurn("ok"))
    Receptionist(config, backend, clock=clock).respond("hi")
    assert {t["name"] for t in backend.calls[0]["tools"]} == {"take_message",
                                                               "transfer_to_human"}
    assert "does not take bookings" in backend.calls[0]["system"]


def test_bug02_toolbox_refuses_booking_tools_when_booking_is_off(clock):
    config = config_with(booking_enabled=False)
    book = AppointmentBook(config)
    box = Toolbox(config, book, clock)
    assert "does not take bookings" in box.run("book_appointment", GOOD)["error"]
    assert "does not take bookings" in box.run("check_availability",
                                               {"date": "2026-12-10"})["error"]
    assert book.appointments == []


def test_bug02_rule_backend_says_no_bookings_and_offers_a_message(clock):
    config = config_with(booking_enabled=False)
    reply = rules(config, clock).respond("Can I book an oil change for Thursday at 10am?")
    assert reply.tool_events == ()
    assert "don't take bookings" in reply.text and "message" in reply.text


def test_bug02_booking_enabled_must_be_true_or_false():
    with pytest.raises(ConfigError, match="booking_enabled"):
        parse_config({**BASE, "booking_enabled": "nope"})
    assert parse_config(BASE).booking_enabled is True


# -- 3. two processes on one book file ---------------------------------------------

def test_bug03_two_books_on_one_file_see_each_other(config, tmp_path):
    path = tmp_path / "book.json"
    first, second = AppointmentBook(config, path), AppointmentBook(config, path)
    first.book(THU, time(10), "Dana Lee", "303-555-0199", "", NOW)
    with pytest.raises(BookingError, match="already booked"):
        second.book(THU, time(10), "Sam Ortiz", "720-555-0110", "", NOW)
    second.book(THU, time(11), "Sam Ortiz", "720-555-0110", "", NOW)
    assert time(11) not in first.open_slots(THU, NOW)
    saved = AppointmentBook(config, path).appointments
    assert sorted((a.start, a.name) for a in saved) == [("10:00", "Dana Lee"),
                                                         ("11:00", "Sam Ortiz")]


def test_bug03_separate_processes_cannot_double_book_or_lose_bookings(tmp_path):
    path = tmp_path / "book.json"
    script = (
        "import sys\n"
        "from datetime import date, datetime, time\n"
        "from receptionist import AppointmentBook, load_config\n"
        "from receptionist.calendar import BookingError\n"
        "config = load_config(sys.argv[1])\n"
        "book = AppointmentBook(config, sys.argv[2])\n"
        "n = int(sys.argv[3])\n"
        "now = datetime(2026, 12, 8, 9, 30)\n"
        "try:\n"
        "    book.book(date(2026, 12, 10), time(10), f'Caller {n}', '303-555-0199', '', now)\n"
        "    print('shared-ok')\n"
        "except BookingError:\n"
        "    print('shared-refused')\n"
        "book.book(date(2026, 12, 9), time(8 + n), f'Caller {n}', '303-555-0199', '', now)\n"
    )
    # The child processes need the package importable even when it is not installed.
    src = str(EXAMPLE.parent.parent / "src")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        filter(None, [src, os.environ.get("PYTHONPATH", "")]))}
    procs = [subprocess.Popen([sys.executable, "-c", script, str(EXAMPLE), str(path), str(n)],
                              stdout=subprocess.PIPE, text=True, env=env) for n in range(6)]
    outputs = [p.communicate(timeout=60)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs)
    assert sum("shared-ok" in out for out in outputs) == 1
    saved = json.loads(path.read_text())
    assert len(saved) == 7                                  # 1 shared slot + 6 own slots
    assert len({(a["day"], a["start"]) for a in saved}) == 7


def test_bug03_a_failed_write_leaves_the_old_file_intact(config, tmp_path, monkeypatch):
    path = tmp_path / "book.json"
    book = AppointmentBook(config, path)
    book.book(THU, time(10), "Dana Lee", "303-555-0199", "", NOW)
    before = path.read_text()
    import os
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(BookStoreError):
        book.book(THU, time(11), "Sam Ortiz", "720-555-0110", "", NOW)
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


# -- 4. threads on one in-memory book ------------------------------------------------

def test_bug04_threads_cannot_double_book_one_slot(book, monkeypatch):
    original = book.slots

    def slow_slots(day):
        time_module.sleep(0.01)   # widen the gap between the check and the append
        return original(day)

    monkeypatch.setattr(book, "slots", slow_slots)
    outcomes = []

    def attempt(n):
        try:
            book.book(THU, time(10), f"Caller {n}", "303-555-0199", "", NOW)
            outcomes.append("ok")
        except BookingError:
            outcomes.append("refused")

    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 1 and len(book.appointments) == 1


def test_bug04_threads_with_their_own_book_on_one_file(config, tmp_path):
    path = tmp_path / "book.json"
    outcomes = []

    def attempt(n):
        try:
            AppointmentBook(config, path).book(THU, time(10), f"Caller {n}", "303-555-0199",
                                               "", NOW)
            outcomes.append("ok")
        except BookingError:
            outcomes.append("refused")

    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 1 and len(json.loads(path.read_text())) == 1


# -- 5. nothing runs after a hand-off ----------------------------------------------

def test_bug05_tool_calls_after_a_transfer_in_the_same_turn_do_not_run(config, clock):
    backend = Scripted(calls(("transfer_to_human", {"reason": "upset caller"}),
                             ("book_appointment", GOOD)),
                       ModelTurn("should never be asked for"))
    agent = Receptionist(config, backend, clock=clock)
    reply = agent.respond("Get me a manager. Also book me Thursday at 10.")
    assert agent.book.appointments == []
    assert [e.name for e in reply.tool_events] == ["transfer_to_human"]
    assert reply.handed_off is True and config.phone in reply.text
    assert len(backend.calls) == 1          # the loop ended; the model was not asked again


def test_bug05_calls_before_the_transfer_still_run_and_history_stays_paired(config, clock):
    backend = Scripted(calls(("check_availability", {"date": "2026-12-10"}),
                             ("transfer_to_human", {"reason": "billing"}),
                             ("take_message", {"name": "D", "phone": "303-555-0199",
                                               "message": "x"})))
    agent = Receptionist(config, backend, clock=clock)
    reply = agent.respond("...")
    assert [e.name for e in reply.tool_events] == ["check_availability", "transfer_to_human"]
    assert agent.toolbox.messages == []
    uses = [b["id"] for b in agent.history[1]["content"] if b["type"] == "tool_use"]
    results = [b["tool_use_id"] for b in agent.history[2]["content"]]
    assert uses == results                  # every tool_use has a result, as the API requires


# -- 6. the business's timezone ------------------------------------------------------

def test_bug06_now_follows_the_configured_zone(config):
    # 03:00 UTC on the 9th is 20:00 on the 8th in Denver: after closing, still Tuesday.
    utc_clock = lambda: datetime(2026, 12, 9, 3, 0, tzinfo=timezone.utc)  # noqa: E731
    backend = Scripted(ModelTurn("ok"))
    agent = Receptionist(config, backend, clock=utc_clock)
    agent.respond("hi")
    assert "Tuesday, December 08, 2026 at 20:00 (America/Denver)" in backend.calls[0]["system"]
    today = agent.toolbox.run("check_availability", {"date": "2026-12-08"})
    assert today["open_slots"] == [] and today["status"] == "past"
    tomorrow = agent.toolbox.run("check_availability", {"date": "2026-12-09"})
    assert tomorrow["open_slots"][0] == "08:00"


def test_bug06_default_clock_is_the_business_zone_not_the_server(config):
    from zoneinfo import ZoneInfo
    from receptionist.config import business_now
    for zone in ("America/Denver", "Asia/Tokyo"):
        cfg = config_with(timezone=zone)
        expected = datetime.now(ZoneInfo(zone)).replace(tzinfo=None)
        assert abs(business_now(cfg) - expected) < timedelta(seconds=5)
    agent = Receptionist(config_with(timezone="Asia/Tokyo"), Scripted())
    expected = datetime.now(ZoneInfo("Asia/Tokyo")).replace(tzinfo=None)
    assert abs(agent.now() - expected) < timedelta(seconds=5)


def test_bug06_unknown_timezone_is_rejected_at_load():
    with pytest.raises(ConfigError, match="timezone.*Mountain time"):
        parse_config({**BASE, "timezone": "Mountain time"})
    assert parse_config({**BASE, "timezone": "America/Denver"}).timezone == "America/Denver"
    assert parse_config(BASE).timezone == "UTC"


# -- 7, 8. nulls and scalars in the config ------------------------------------------

def test_bug07_null_address_and_tone_do_not_become_the_word_none():
    config = parse_config({**BASE, "address": None, "tone": None, "timezone": None})
    assert config.address == "" and config.tone == "Friendly and brief."
    assert config.timezone == "UTC"


def test_bug08_a_single_line_where_a_list_is_expected_is_one_item():
    config = parse_config({**BASE, "services": "Oil change", "escalate_when": "Refunds",
                           "never_do": "Quote repairs"})
    assert config.service_names() == ["Oil change"]
    assert config.escalate_when == ("Refunds",) and config.never_do == ("Quote repairs",)


@pytest.mark.parametrize("field, value", [
    ("services", {"name": "Oil change"}), ("services", 5), ("faq", "What?"),
    ("escalate_when", {"a": 1}), ("never_do", [["nested"]]), ("name", ["A"]),
])
def test_bug08_wrong_shapes_are_rejected_by_name(field, value):
    with pytest.raises(ConfigError, match=field):
        parse_config({**BASE, field: value})


# -- 9. errors that used to be tracebacks ------------------------------------------

def run_cli(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.err


def assert_one_line_config_error(code, err):
    assert code == 2
    assert err.startswith("Config error: ") and err.count("\n") == 1
    assert "Traceback" not in err


@pytest.mark.parametrize("text", [
    "name: A\nphone: '1'\nhours: 9-5\n",
    "name: A\nphone: '1'\nhours: [mon, tue]\n",
    "name: A\nphone: '1'\nhours: {mon: 9-5}\n",
    "name: A\nphone: '1'\nservices: {a: b}\n",
    "- just\n- a list\n",
    "name: [unclosed\n",
])
def test_bug09_malformed_configs_exit_2_with_one_line(tmp_path, capsys, text):
    path = tmp_path / "business.yaml"
    path.write_text(text)
    assert_one_line_config_error(*run_cli(capsys, str(path)))


def test_bug09_unreadable_config_files_exit_2(tmp_path, capsys):
    binary = tmp_path / "latin1.yaml"
    binary.write_bytes("name: Caf\xe9\nphone: '1'\n".encode("latin-1"))
    assert_one_line_config_error(*run_cli(capsys, str(binary)))
    assert_one_line_config_error(*run_cli(capsys, str(tmp_path)))            # a directory
    assert_one_line_config_error(*run_cli(capsys, str(tmp_path / "nope.yaml")))


@pytest.mark.parametrize("content", [
    "{not json", '{"day": "2026-12-10"}', '[{"day": "2026-12-10"}]', "[1, 2]",
    '[{"day": "x", "start": "10:00", "name": "A", "phone": "1", "extra": 1}]',
    '[{"day": 20261210, "start": "10:00", "name": "A", "phone": "3035550199"}]',
])
def test_bug09_corrupt_or_wrong_shaped_book_file_exits_2(tmp_path, capsys, content):
    book = tmp_path / "book.json"
    book.write_text(content)
    assert_one_line_config_error(*run_cli(capsys, str(EXAMPLE), "--book", str(book)))
    assert book.read_text() == content       # never overwritten


def test_bug09_book_path_that_is_a_directory_exits_2(tmp_path, capsys):
    assert_one_line_config_error(*run_cli(capsys, str(EXAMPLE), "--book", str(tmp_path)))


def test_bug09_claude_backend_without_the_sdk_exits_2(capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)     # makes `import anthropic` fail
    code, err = run_cli(capsys, str(EXAMPLE), "--backend", "claude")
    assert_one_line_config_error(code, err)
    assert "anthropic" in err and "pip install" in err


# -- 10. unknown keys, closed days, unquoted times -----------------------------------

@pytest.mark.parametrize("key, hint", [("servces", "services"), ("adress", "address"),
                                       ("escalate", "escalate_when"), ("hour", "hours")])
def test_bug10_unknown_keys_are_rejected_with_a_hint(key, hint):
    with pytest.raises(ConfigError) as exc:
        parse_config({**BASE, key: []})
    assert key in str(exc.value) and f"did you mean '{hint}'" in str(exc.value).lower()


def test_bug10_unknown_keys_inside_entries_are_rejected_too():
    with pytest.raises(ConfigError, match="cost"):
        parse_config({**BASE, "services": [{"name": "Oil change", "cost": "$69"}]})
    with pytest.raises(ConfigError, match="question"):
        parse_config({**BASE, "faq": [{"question": "Q", "a": "A"}]})


@pytest.mark.parametrize("value", ["closed", "Closed", None, False])
def test_bug10_a_day_can_be_marked_closed(value):
    config = parse_config({**BASE, "hours": {"mon": ["08:00", "17:00"], "sat": value}})
    assert config.hours_for(5) is None and config.hours_for(0) is not None


def test_bug10_unquoted_times_get_a_message_about_quoting(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("name: A\nphone: '1'\nhours:\n  mon: [8:00, 17:00]\n")
    with pytest.raises(ConfigError, match="quote") as exc:
        load_config(path)
    assert "hours.mon" in str(exc.value)


def test_bug10_duplicate_keys_in_the_file_are_rejected(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("name: A\nphone: '1'\nphone: '2'\n")
    with pytest.raises(ConfigError, match="phone.*twice|more than once"):
        load_config(path)


# -- 11. why a day has no times --------------------------------------------------------

def test_bug11_check_availability_says_why_a_day_is_empty(config, book):
    late = lambda: datetime(2026, 12, 8, 17, 30)  # noqa: E731  Tuesday, after closing
    box = Toolbox(config, book, late)
    assert box.run("check_availability", {"date": "2026-12-07"})["status"] == "past"
    today = box.run("check_availability", {"date": "2026-12-08"})
    assert today["status"] == "past" and today["closed"] is False
    assert "today" in today["detail"]
    assert box.run("check_availability", {"date": "2026-12-12"})["status"] == "closed"
    assert box.run("check_availability", {"date": "2026-12-10"})["status"] == "open"
    for slot in book.slots(THU):
        book.book(THU, slot, "Dana Lee", "303-555-0199", "", late())
    full = box.run("check_availability", {"date": "2026-12-10"})
    assert full["status"] == "fully_booked" and full["open_slots"] == []


def test_bug11_rule_backend_wording_matches_the_reason(config):
    late = lambda: datetime(2026, 12, 8, 17, 30)  # noqa: E731
    yesterday = rules(config, late).respond("Can I book an appointment on 2026-12-07?")
    assert "already passed" in yesterday.text and "fully booked" not in yesterday.text
    today = rules(config, late).respond("Can I book an appointment today?")
    assert "no more times" in today.text.lower() and "fully booked" not in today.text
    closed = rules(config, late).respond("Can I book an appointment Saturday?")
    assert "closed on Saturday" in closed.text


def test_bug11_a_weekday_whose_time_has_passed_means_next_week(config):
    friday_evening = lambda: datetime(2026, 12, 11, 17, 0)  # noqa: E731
    reply = rules(config, friday_evening).respond("Can I book Friday at 8am?")
    assert reply.tool_events[0].args == {"date": "2026-12-18"}
    assert "8:00 AM on Friday" in reply.text
    # ...but earlier the same day it still means today
    friday_morning = lambda: datetime(2026, 12, 11, 7, 0)  # noqa: E731
    reply = rules(config, friday_morning).respond("Can I book Friday at 8am?")
    assert reply.tool_events[0].args == {"date": "2026-12-11"}


# -- 12. getting out of a flow ---------------------------------------------------------

def test_bug12_fact_questions_and_never_mind_break_out_of_booking(config, clock):
    agent = rules(config, clock)
    assert "What day" in agent.respond("I want to book an oil change").text
    assert "Monday: 08:00" in agent.respond("what are your hours?").text
    assert "1200 Example St" in agent.respond("where are you located?").text
    cancelled = agent.respond("actually never mind")
    assert "What day" not in cancelled.text and "No problem" in cancelled.text
    # the flow is really gone: a day on its own no longer books
    after = agent.respond("Thursday")
    assert after.tool_events == ()


def test_bug12_a_booking_can_resume_after_a_question(config, clock):
    agent = rules(config, clock)
    agent.respond("I want to book an oil change")
    agent.respond("what are your hours?")
    resumed = agent.respond("Thursday at 10am")
    assert resumed.tool_events[0].name == "check_availability"


def test_bug12_message_flow_does_not_swallow_every_later_line(config, clock):
    agent = rules(config, clock)
    assert "name" in agent.respond("Can someone call me back about my truck?").text
    assert "Monday: 08:00" in agent.respond("what are your hours?").text
    assert "$69" in agent.respond("how much is an oil change?").text
    assert "No problem" in agent.respond("never mind, forget it").text
    assert "not sure" in agent.respond("Do you sell tires for a 1962 tractor?").text
    assert agent.toolbox.messages == []


# -- 13/14. escalation and names in the offline backend -------------------------------

@pytest.mark.parametrize("line", [
    "my brakes just failed on the highway",
    "There's smoke coming from under the hood",
    "This is an emergency",
    "Let me speak to a manager",
    "Is there a manager I can talk to?",
    "I want a refund",
    "Can I talk to a real person?",
    "I'm going to call my lawyer",
])
def test_bug13_rule_backend_escalates_requests_and_emergencies(config, clock, line):
    reply = rules(config, clock).respond(line)
    assert reply.handed_off is True and reply.tool_events[0].name == "transfer_to_human"


@pytest.mark.parametrize("line, expected", [
    ("I was a manager at Jiffy Lube, how much is an oil change?", "$69"),
    ("My manager wants to know your hours", "Monday: 08:00"),
    ("Do you do brake inspections? How much?", "Free"),
])
def test_bug13_a_keyword_in_passing_does_not_escalate(config, clock, line, expected):
    reply = rules(config, clock).respond(line)
    assert reply.handed_off is False and expected in reply.text


@pytest.mark.parametrize("line, name", [
    ("my name is dana lee, 303-555-0199", "Dana Lee"),
    ("My name is Mary-Jane O'Neil, 303-555-0199", "Mary-Jane O'Neil"),
    ("it's d'angelo ruiz-ortega, 303-555-0199", None),          # no name phrase: not guessed
    ("name's sam ortiz and my number is 303-555-0199", "Sam Ortiz"),
    ("this is Dana Lee, 303-555-0199", "Dana Lee"),
    ("i'm dana lee, 303-555-0199", "Dana Lee"),
])
def test_bug14_names_are_captured_in_any_case_with_hyphens_and_apostrophes(
        config, clock, line, name):
    agent = rules(config, clock)
    agent.respond("Can someone call me back about my truck?")
    agent.respond(line)
    saved = agent.toolbox.messages
    assert (saved[0]["name"] if saved else None) == name


def test_bug14_ordinary_sentences_are_not_mistaken_for_names(config, clock):
    agent = rules(config, clock)
    agent.respond("Can someone call me back about my truck?")
    agent.respond("i'm not sure, my number is 303-555-0199")
    agent.respond("this is ridiculous")
    assert agent.toolbox.messages == []


def test_bug14_the_offline_backend_says_what_it_does_not_read():
    doc = " ".join((RuleBackend.__doc__ or "").split())
    assert "does not read `escalate_when` or `never_do`" in doc
    readme = " ".join((EXAMPLE.parent.parent / "README.md").read_text().split())
    assert "does not read `escalate_when` or `never_do`" in readme


# -- 15. loose argument validation -----------------------------------------------------

@pytest.mark.parametrize("change, fragment", [
    ({"date": "9999-12-30"}, "days ahead"),
    ({"date": "2027-03-01"}, "days ahead"),
    ({"date": "20261210"}, "YYYY-MM-DD"),
    ({"date": "2026-12-10T10:00"}, "YYYY-MM-DD"),
    ({"time": " 10: 00"}, "HH:MM"),
    ({"time": "10:00:00"}, "HH:MM"),
    ({"time": "1000"}, "HH:MM"),
    ({"phone": "0000000"}, "phone"),
    ({"phone": "303-555-0199 or maybe not, who knows what my number is"}, "phone"),
    ({"name": "x" * 1_000_000}, "name"),
    ({"name": "   "}, "name"),
])
def test_bug15_implausible_bookings_are_refused(config, book, clock, change, fragment):
    result = Toolbox(config, book, clock).run("book_appointment", {**GOOD, **change})
    assert fragment in result["error"] and book.appointments == []


def test_bug15_names_and_services_are_normalised(config, book, clock):
    box = Toolbox(config, book, clock)
    result = box.run("book_appointment", {**GOOD, "name": "Dana\n  Lee\t",
                                          "service": "  oil CHANGE "})
    assert result["booked"] is True
    appointment = book.appointments[0]
    assert appointment.name == "Dana Lee" and appointment.service == "Oil change"


def test_bug15_booking_horizon_is_configurable(book, clock):
    config = config_with(max_days_ahead=3)
    box = Toolbox(config, AppointmentBook(config), clock)
    assert box.run("book_appointment", GOOD)["booked"] is True            # 2 days ahead
    late = box.run("book_appointment", {**GOOD, "date": "2026-12-14"})    # 6 days ahead
    assert "3 days ahead" in late["error"]
    assert box.run("check_availability", {"date": "2026-12-14"})["status"] == "too_far_ahead"
    with pytest.raises(ConfigError, match="max_days_ahead"):
        config_with(max_days_ahead=0)


def test_bug15_take_message_needs_a_name_a_phone_and_a_real_boolean(config, book, clock):
    box = Toolbox(config, book, clock)
    ok = {"name": "Dana", "phone": "303-555-0199", "message": "Call me"}
    assert "name" in box.run("take_message", {**ok, "name": ""})["error"]
    assert "phone" in box.run("take_message", {**ok, "phone": ""})["error"]
    assert "phone" in box.run("take_message", {**ok, "phone": "0000000"})["error"]
    assert "bad arguments" in box.run("take_message", {**ok, "urgent": "false"})["error"]
    assert "too long" in box.run("take_message", {**ok, "message": "x" * 5000})["error"]
    assert box.messages == []
    assert box.run("take_message", {**ok, "message": "Line one\nLine two", "urgent": False})
    assert box.messages[0]["message"] == "Line one Line two"
    assert box.messages[0]["urgent"] is False


def test_bug15_one_conversation_cannot_fill_the_calendar(config, clock):
    box = Toolbox(config, AppointmentBook(config), clock)
    for hour in ("09:00", "10:00"):
        assert box.run("book_appointment", {**GOOD, "time": hour})["booked"] is True
    third = box.run("book_appointment", {**GOOD, "time": "11:00"})
    assert "2 appointments" in third["error"] and len(box.book.appointments) == 2
    with pytest.raises(ConfigError, match="max_bookings_per_conversation"):
        config_with(max_bookings_per_conversation=-1)


# -- 16. an empty model turn -----------------------------------------------------------

@pytest.mark.parametrize("turn", [ModelTurn(""), ModelTurn("   \n")])
def test_bug16_an_empty_turn_fails_safe_and_is_not_stored(config, clock, turn):
    agent = Receptionist(config, Scripted(turn), clock=clock)
    reply = agent.respond("hello?")
    assert reply.text.strip() and reply.handed_off is True
    assert agent.toolbox.transfers == ["model returned an empty reply"]
    for message in agent.history:
        if isinstance(message["content"], list):
            assert all(b.get("text", "x").strip() for b in message["content"]
                       if b["type"] == "text")


# -- 17. the offline backend's marker ------------------------------------------------

def test_bug17_text_from_other_backends_is_passed_through_untouched(config, clock):
    text = "Type [message] in the subject line. [message]"
    agent = Receptionist(config, Scripted(ModelTurn(text)), clock=clock)
    assert agent.respond("how do I reach you?").text == text
    assert agent.transcript()[-1]["text"] == text


def test_bug17_the_rule_backend_never_shows_a_marker(config, clock):
    agent = rules(config, clock)
    reply = agent.respond("Can someone call me back?")
    assert "[" not in reply.text
    assert all("[message]" not in json.dumps(m) for m in agent.history)


# -- transcript -------------------------------------------------------------------------

def test_transcript_includes_fail_safe_internal_transfer_and_later_replies(config, clock):
    class Down:
        def complete(self, system, messages, tools):
            raise TimeoutError("api timeout")

    agent = Receptionist(config, Down(), clock=clock)
    first = agent.respond("hello")
    second = agent.respond("anyone there?")
    lines = agent.transcript()
    assert [line["speaker"] for line in lines] == [
        "caller", "tool_call", "tool_result", "agent", "caller", "agent"]
    assert lines[1]["tool"] == "transfer_to_human" and lines[1]["internal"] is True
    assert lines[1]["args"] == {"reason": "model error: TimeoutError"}
    assert lines[3]["text"] == first.text and lines[5]["text"] == second.text


def test_transcript_marks_tool_calls_skipped_after_a_hand_off(config, clock):
    backend = Scripted(calls(("transfer_to_human", {"reason": "upset"}),
                             ("book_appointment", GOOD)))
    agent = Receptionist(config, backend, clock=clock)
    reply = agent.respond("manager, now")
    lines = agent.transcript()
    skipped = [line for line in lines if line.get("skipped")]
    assert [line["tool"] for line in skipped] == ["book_appointment"]
    assert lines[-1] == {"speaker": "agent", "text": reply.text}


# -- call log ---------------------------------------------------------------------------

def test_call_log_writes_one_json_line_per_call(config, clock, tmp_path):
    from receptionist import CallLog
    path = tmp_path / "logs" / "calls.jsonl"
    log = CallLog(path)

    booking = rules(config, clock)
    booking.respond("Book me Thursday at 10am, my name is Sam Ortiz, 720-555-0110")
    log.record(booking)

    upset = rules(config, clock)
    upset.respond("What are your hours?")
    upset.respond("I want a refund")
    log.record(upset)

    message = rules(config, clock)
    message.respond("Can someone call me back about my truck?")
    message.respond("I'm Dana Lee, 303-555-0199")
    log.record(message)

    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 3
    first, second, third = records
    assert first["turns"] == 1 and first["bookings"] == 1 and first["handed_off"] is False
    assert [c["tool"] for c in first["tool_calls"]] == ["check_availability",
                                                       "book_appointment"]
    assert all(c["ok"] for c in first["tool_calls"])
    assert second["turns"] == 2 and second["handed_off"] is True
    assert second["handoff_reason"] == "I want a refund" and second["handoff_kind"] == "requested"
    assert third["messages"] == 1 and third["bookings"] == 0
    assert first["business"] == config.name and first["ended"].startswith("2026-12-08T09:30")


def test_call_log_records_fail_safe_hand_offs(config, clock, tmp_path):
    from receptionist import CallLog
    agent = Receptionist(config, Scripted(ModelTurn("")), clock=clock)
    agent.respond("hello")
    path = tmp_path / "calls.jsonl"
    CallLog(path).record(agent)
    record = json.loads(path.read_text())
    assert record["handoff_kind"] == "fail_safe"
    assert record["handoff_reason"] == "model returned an empty reply"


def feed(monkeypatch, *lines):
    queue = list(lines)

    def fake_input(prompt=""):
        if not queue:
            raise EOFError
        return queue.pop(0)
    monkeypatch.setattr("builtins.input", fake_input)


def test_cli_log_flag_and_report_command(tmp_path, capsys, monkeypatch):
    log = tmp_path / "calls.jsonl"
    feed(monkeypatch, "What are your hours?", "I want a refund")
    assert main([str(EXAMPLE), "--log", str(log)]) == 0
    feed(monkeypatch, "Can someone call me back?", "My name is Dana Lee, 303-555-0199")
    assert main([str(EXAMPLE), "--log", str(log), "--show-tools"]) == 0
    feed(monkeypatch)                         # caller hangs up straight away: nothing to log
    assert main([str(EXAMPLE), "--log", str(log)]) == 0
    capsys.readouterr()
    assert len(log.read_text().splitlines()) == 2

    assert main(["report", str(log)]) == 0
    out = capsys.readouterr().out
    assert "Calls: 2" in out and "Messages taken: 1" in out and "Bookings: 0" in out
    assert "Hand-offs: 1" in out and "I want a refund" in out


def test_cli_report_errors_exit_2(tmp_path, capsys):
    assert main(["report", str(tmp_path / "missing.jsonl")]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n")
    assert main(["report", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and "line 1" in err


def test_cli_log_path_that_cannot_be_written_exits_2(tmp_path, capsys):
    code, err = run_cli(capsys, str(EXAMPLE), "--log", str(tmp_path))
    assert code == 2 and "log" in err.lower()


def test_existing_cli_usage_still_works(capsys, monkeypatch, tmp_path):
    feed(monkeypatch, "What are your hours?")
    assert main([str(EXAMPLE), "--show-tools", "--book", str(tmp_path / "data" / "b.json")]) == 0
    out = capsys.readouterr().out
    assert "Front Range Auto Repair receptionist (rules backend)" in out
    assert "Monday: 08:00" in out
