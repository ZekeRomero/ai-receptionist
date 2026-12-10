"""The output-side fact guard: money amounts and clock times must be backed by a source."""
import json

import pytest

from receptionist import Receptionist, RuleBackend
from receptionist.backends import ModelTurn, ToolCall
from receptionist.calllog import CallLog, read_log, summarize
from receptionist.config import ConfigError, parse_config
from receptionist.factguard import (FALLBACK_REPLY, allowed_facts, extract_money,
                                    extract_times, unsupported)


class Scripted:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.calls = []

    def complete(self, system, messages, tools):
        self.calls.append({"system": system, "messages": [dict(m) for m in messages]})
        return self.turns.pop(0)


def call(tool, /, **args):
    return ModelTurn(tool_calls=(ToolCall(f"t_{tool}", tool, args),))


# -- extraction -----------------------------------------------------------------------

@pytest.mark.parametrize("sentence, amounts", [
    ("An oil change is $69.", ["69.00"]),
    ("That's $1,250.50 total", ["1250.50"]),
    ("about 45 dollars", ["45.00"]),
    ("$69.00 or $ 120", ["69.00", "120.00"]),
    ("Call (303) 555-0142", []),
    ("We're at 1200 Example St", []),
])
def test_extract_money(sentence, amounts):
    assert [str(a) for a in extract_money(sentence)] == amounts


@pytest.mark.parametrize("sentence, minutes", [
    ("Come at 10am", [{600}]),
    ("10:30 p.m. works", [{1350}]),
    ("we have 14:00", [{840}]),
    ("we have 2:00", [{120, 840}]),          # no am/pm: either half of the day
    ("open at noon", [{720}]),
    ("Call (303) 555-0142", []),
    ("We open at 8.", []),                   # a bare number is not read as a time
])
def test_extract_times(sentence, minutes):
    assert extract_times(sentence) == minutes


# -- allowed sources ------------------------------------------------------------------

def test_config_prices_and_hours_are_allowed(config):
    money, times = allowed_facts(config, [])
    assert {"69.00", "120.00"} <= {str(m) for m in money}
    assert {480, 1020, 960} <= times          # 08:00, 17:00 and Friday's 16:00


def test_tool_results_and_caller_times_are_allowed(config):
    history = [
        {"role": "user", "content": "Can I come at 3pm? Is it $50?"},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                      "content": json.dumps({"open_slots": ["10:00"]})}]},
    ]
    money, times = allowed_facts(config, history)
    assert {600, 900} <= times
    assert "50.00" not in {str(m) for m in money}   # a caller's price is not a fact


def test_unsupported_lists_each_unbacked_value(config):
    money, times = allowed_facts(config, [])
    found = unsupported("Oil change is $69, a tune-up is $45, ready by 6pm.", money, times)
    assert found == [{"kind": "money", "value": "$45"}, {"kind": "time", "value": "6pm"}]


# -- in the agent ---------------------------------------------------------------------

def test_a_backed_reply_goes_out_untouched(config, clock):
    agent = Receptionist(config, Scripted(ModelTurn("An oil change is $69.")), clock=clock)
    assert agent.respond("price?").text == "An oil change is $69."
    assert agent.fact_guard_events == []


def test_an_invented_price_is_regenerated_once_with_a_correction(config, clock):
    backend = Scripted(ModelTurn("A tune-up is $45."),
                       ModelTurn("I don't have a price for that. Can I take a message?"))
    agent = Receptionist(config, backend, clock=clock)
    reply = agent.respond("how much is a tune-up?")
    assert reply.text.startswith("I don't have a price")
    assert "$45" in backend.calls[1]["system"]          # the correction names the value
    assert all("$45" not in json.dumps(m) for m in agent.history)   # never sent, never kept
    assert agent.fact_guard_events == [
        {"kind": "money", "value": "$45", "action": "regenerated"}]


def test_a_second_violation_falls_back_to_taking_a_message(config, clock):
    backend = Scripted(ModelTurn("A tune-up is $45."), ModelTurn("Fine, it's $40."))
    agent = Receptionist(config, backend, clock=clock)
    reply = agent.respond("how much is a tune-up?")
    assert reply.text == FALLBACK_REPLY and reply.handed_off is False
    assert [e["action"] for e in agent.fact_guard_events] == ["regenerated", "fallback"]
    assert agent.transcript()[-1]["text"] == FALLBACK_REPLY


def test_an_invented_time_is_caught_but_a_tool_time_is_not(config, clock):
    backend = Scripted(call("check_availability", date="2026-12-10"),
                       ModelTurn("Thursday I have 10:00 AM or 7:15 PM."),
                       ModelTurn("Thursday I have 10:00 AM."))
    agent = Receptionist(config, backend, clock=clock)
    assert agent.respond("Thursday?").text == "Thursday I have 10:00 AM."
    assert agent.fact_guard_events[0]["value"] == "7:15 PM"


def test_echoing_the_callers_time_is_allowed(config, clock):
    text = "Sorry, 6:30pm isn't open."
    agent = Receptionist(config, Scripted(ModelTurn(text)), clock=clock)
    assert agent.respond("Can I come at 6:30pm Thursday?").text == text


def test_the_guard_can_be_switched_off(config, clock):
    from dataclasses import replace
    agent = Receptionist(replace(config, fact_guard=False),
                         Scripted(ModelTurn("A tune-up is $45.")), clock=clock)
    assert agent.respond("price?").text == "A tune-up is $45."


def test_fact_guard_config_key_is_a_boolean():
    assert parse_config({"name": "A", "phone": "1"}).fact_guard is True
    assert parse_config({"name": "A", "phone": "1", "fact_guard": False}).fact_guard is False
    with pytest.raises(ConfigError, match="fact_guard"):
        parse_config({"name": "A", "phone": "1", "fact_guard": "yes"})


def test_violations_are_logged_and_reported(config, clock, tmp_path):
    agent = Receptionist(config, Scripted(ModelTurn("It's $45."), ModelTurn("It's $40.")),
                         clock=clock)
    agent.respond("price?")
    path = tmp_path / "calls.jsonl"
    CallLog(path).record(agent)
    record = read_log(path)[0]
    assert record["fact_guard"] == [
        {"kind": "money", "value": "$45", "action": "regenerated"},
        {"kind": "money", "value": "$40", "action": "fallback"}]
    assert "Fact-guard blocks: 2 (1 fell back to taking a message)" in summarize([record])


def test_the_rule_backend_never_trips_the_guard(config, clock):
    agent = Receptionist(config, RuleBackend(config, clock), clock=clock)
    for line in ["What are your hours?", "How much is a diagnostic?",
                 "Book Thursday at 3pm", "My name is Dana Lee, 303-555-0199"]:
        agent.respond(line)
    assert agent.fact_guard_events == []
    assert agent.book.appointments[0].start == "15:00"
