"""ClaudeBackend robustness: timeouts, retries, stop reasons, history cap, token usage.

Everything runs against a fake client; nothing here touches the network.
"""
import json
from types import SimpleNamespace

import pytest

from receptionist import ClaudeBackend, Receptionist
from receptionist.backends import ModelTurnError, trim_history
from receptionist.calllog import CallLog, read_log, summarize
from receptionist.tools import TOOLS


def text(value):
    return SimpleNamespace(type="text", text=value)


def tool_use(tool, /, **args):
    return SimpleNamespace(type="tool_use", id=f"toolu_{tool}", name=tool, input=args)


def response(*blocks, stop_reason="end_turn", input_tokens=100, output_tokens=20):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                            cache_creation_input_tokens=None, cache_read_input_tokens=0)
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage)


class StatusError(Exception):
    """Shaped like the SDK's APIStatusError: a status code and a response with headers."""

    def __init__(self, status, headers=None):
        super().__init__(f"status {status}")
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


class APIConnectionError(Exception):
    """Same class name as the SDK's; the backend classifies by name, not by import."""


class FakeClient:
    """Each item is returned, or raised if it is an exception."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def backend(client, **kwargs):
    sleeps = []
    made = ClaudeBackend(model="m", client=client, sleep=sleeps.append, **kwargs)
    return made, sleeps


USER = [{"role": "user", "content": "hi"}]


# -- timeout --------------------------------------------------------------------------

def test_every_request_carries_the_timeout():
    client = FakeClient(response(text("hello")))
    made, _ = backend(client, timeout=12.5)
    made.complete("sys", USER, TOOLS)
    assert client.requests[0]["timeout"] == 12.5


# -- retries --------------------------------------------------------------------------

@pytest.mark.parametrize("error", [StatusError(429), StatusError(529), StatusError(500),
                                   StatusError(503), APIConnectionError("reset")])
def test_transient_errors_are_retried_then_succeed(error):
    client = FakeClient(error, response(text("hello")))
    made, sleeps = backend(client)
    assert made.complete("sys", USER, TOOLS).text == "hello"
    assert len(client.requests) == 2 and len(sleeps) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_client_errors_are_not_retried(status):
    client = FakeClient(StatusError(status), response(text("never reached")))
    made, sleeps = backend(client)
    with pytest.raises(StatusError):
        made.complete("sys", USER, TOOLS)
    assert len(client.requests) == 1 and sleeps == []


def test_retries_are_bounded_and_back_off_exponentially():
    client = FakeClient(*[StatusError(529)] * 5)
    made, sleeps = backend(client, max_retries=2, backoff=0.5)
    with pytest.raises(StatusError):
        made.complete("sys", USER, TOOLS)
    assert len(client.requests) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_after_header_is_honoured_but_capped():
    client = FakeClient(StatusError(429, {"retry-after": "3"}),
                        StatusError(429, {"retry-after": "999"}), response(text("ok")))
    made, sleeps = backend(client, max_retries=2, max_backoff=8.0)
    made.complete("sys", USER, TOOLS)
    assert sleeps == [3.0, 8.0]


def test_should_retry_false_header_stops_retries():
    client = FakeClient(StatusError(500, {"x-should-retry": "false"}), response(text("x")))
    made, sleeps = backend(client)
    with pytest.raises(StatusError):
        made.complete("sys", USER, TOOLS)
    assert sleeps == []


def test_persistent_overload_reaches_the_caller_as_a_hand_off(config, clock):
    client = FakeClient(*[StatusError(529)] * 3)
    made, _ = backend(client, max_retries=2)
    agent = Receptionist(config, made, clock=clock)
    reply = agent.respond("hello")
    assert reply.handed_off and agent.handoff_kind == "fail_safe"
    assert agent.toolbox.transfers == ["model error: StatusError"]


# -- stop reasons ---------------------------------------------------------------------

@pytest.mark.parametrize("reason", ["end_turn", "stop_sequence"])
def test_normal_stop_reasons_pass_text_through(reason):
    turn = backend(FakeClient(response(text("hi"), stop_reason=reason)))[0].complete(
        "sys", USER, TOOLS)
    assert turn.text == "hi" and turn.stop_reason == reason


def test_tool_use_stop_reason_returns_the_calls():
    client = FakeClient(response(tool_use("check_availability", date="2026-12-10"),
                                 stop_reason="tool_use"))
    turn = backend(client)[0].complete("sys", USER, TOOLS)
    assert turn.tool_calls[0].name == "check_availability"


def test_tool_use_stop_reason_without_a_tool_call_is_an_error():
    client = FakeClient(response(text("let me check"), stop_reason="tool_use"))
    with pytest.raises(ModelTurnError, match="tool_use"):
        backend(client)[0].complete("sys", USER, TOOLS)


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "pause_turn",
                                    "model_context_window_exceeded", "something_new"])
def test_truncated_refused_or_unknown_turns_fail_safe(reason, config, clock):
    client = FakeClient(response(text("We charge $4"), stop_reason=reason))
    agent = Receptionist(config, backend(client)[0], clock=clock)
    reply = agent.respond("how much?")
    assert reply.handed_off is True and "$4" not in reply.text
    assert agent.toolbox.transfers[0].startswith("model error: ModelTurnError")
    assert reason in agent.toolbox.transfers[0]


def test_max_tokens_never_runs_a_possibly_truncated_tool_call(config, clock):
    client = FakeClient(response(tool_use("book_appointment", date="2026-12-10",
                                          time="10:00", name="A", phone="3035550199"),
                                 stop_reason="max_tokens"))
    agent = Receptionist(config, backend(client)[0], clock=clock)
    agent.respond("book me")
    assert agent.book.appointments == []


def test_a_missing_stop_reason_is_accepted_for_older_fakes():
    client = FakeClient(SimpleNamespace(content=[text("hi")]))
    turn = backend(client)[0].complete("sys", USER, TOOLS)
    assert turn.text == "hi" and turn.stop_reason == "" and turn.usage is None


# -- history cap ----------------------------------------------------------------------

def _exchange(n):
    """One caller line, a tool call, its result and an answer: four messages."""
    return [
        {"role": "user", "content": f"line {n}"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}",
                                           "name": "check_availability",
                                           "input": {"date": "2026-12-10"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}",
                                      "content": "{}"}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"answer {n}"}]},
    ]


def test_trim_history_keeps_short_histories_whole():
    history = _exchange(1)
    assert trim_history(history, 40) == history


def test_trim_history_starts_on_a_caller_line_and_never_splits_tool_pairs():
    history = [m for n in range(10) for m in _exchange(n)] + [
        {"role": "user", "content": "latest"}]
    for cap in range(1, 20):
        kept = trim_history(history, cap)
        assert kept[0]["role"] == "user" and isinstance(kept[0]["content"], str)
        assert kept[-1]["content"] == "latest"
        ids_used = {b["id"] for m in kept if isinstance(m["content"], list)
                    for b in m["content"] if b["type"] == "tool_use"}
        ids_answered = {b["tool_use_id"] for m in kept if isinstance(m["content"], list)
                        for b in m["content"] if b["type"] == "tool_result"}
        assert ids_used == ids_answered


def test_trim_history_keeps_the_current_turn_even_when_it_exceeds_the_cap():
    history = _exchange(1) + _exchange(2)[:3]   # the turn in progress: user, tool, result
    kept = trim_history(history, 2)
    assert kept == history[4:]


def test_backend_sends_a_capped_history_but_the_agent_keeps_all_of_it(config, clock):
    client = FakeClient(*[response(text("Sure.")) for _ in range(30)])
    agent = Receptionist(config, backend(client, max_history_messages=6)[0], clock=clock)
    for n in range(30):
        agent.respond(f"question {n}")
    assert len(client.requests[-1]["messages"]) <= 6
    assert client.requests[-1]["messages"][-1]["content"] == "question 29"
    assert len(agent.history) == 60


# -- token usage ----------------------------------------------------------------------

def test_usage_is_captured_per_call_and_summed_per_reply(config, clock):
    client = FakeClient(
        response(tool_use("check_availability", date="2026-12-10"), stop_reason="tool_use",
                 input_tokens=500, output_tokens=40),
        response(text("Thursday has 10:00 open."), input_tokens=650, output_tokens=12),
    )
    agent = Receptionist(config, backend(client)[0], clock=clock)
    reply = agent.respond("anything Thursday?")
    assert reply.usage == {"input_tokens": 1150, "output_tokens": 52,
                           "cache_read_input_tokens": 0, "model_calls": 2}
    assert agent.usage == reply.usage


def test_usage_reaches_the_call_log_and_the_report(config, clock, tmp_path):
    client = FakeClient(response(text("Hi there."), input_tokens=300, output_tokens=7))
    agent = Receptionist(config, backend(client)[0], clock=clock)
    agent.respond("hello")
    path = tmp_path / "calls.jsonl"
    CallLog(path).record(agent)
    record = json.loads(path.read_text())
    assert record["usage"] == {"input_tokens": 300, "output_tokens": 7,
                               "cache_read_input_tokens": 0, "model_calls": 1}
    assert "Tokens: 300 in, 7 out over 1 model call" in summarize(read_log(path))


def test_backends_without_usage_still_count_model_calls(config, clock):
    from receptionist import RuleBackend
    agent = Receptionist(config, RuleBackend(config, clock), clock=clock)
    reply = agent.respond("What are your hours?")
    assert reply.usage == {"model_calls": 1}
