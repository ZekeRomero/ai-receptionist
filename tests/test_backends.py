from types import SimpleNamespace

from receptionist import ClaudeBackend, Receptionist, RuleBackend
from receptionist.tools import TOOLS


class FakeAnthropic:
    """Mimics the shape of anthropic.Anthropic().messages.create responses."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        return SimpleNamespace(content=self.responses.pop(0))


def text(value):
    return SimpleNamespace(type="text", text=value)


def tool_use(tool, /, **args):
    return SimpleNamespace(type="tool_use", id=f"toolu_{tool}", name=tool, input=args)


def test_claude_backend_parses_text_and_tool_use_blocks():
    client = FakeAnthropic([text("Let me check. "), tool_use("check_availability",
                                                              date="2026-12-10")])
    turn = ClaudeBackend(model="test-model", client=client).complete("sys", [], TOOLS)
    assert turn.text == "Let me check."
    assert turn.tool_calls[0].name == "check_availability"
    assert turn.tool_calls[0].args == {"date": "2026-12-10"}
    request = client.requests[0]
    assert request["model"] == "test-model" and request["system"] == "sys"
    assert request["tools"] is TOOLS


def test_claude_backend_drives_a_full_booking(config, clock):
    client = FakeAnthropic(
        [tool_use("check_availability", date="2026-12-10")],
        [tool_use("book_appointment", date="2026-12-10", time="10:00", name="Dana Lee",
                  phone="303-555-0199", service="Oil change")],
        [text("You're all set for Thursday at 10.")],
    )
    agent = Receptionist(config, ClaudeBackend(model="m", client=client), clock=clock)
    reply = agent.respond("Oil change Thursday at 10, Dana Lee, 303-555-0199")
    assert reply.text == "You're all set for Thursday at 10."
    assert [a.start for a in agent.book.appointments] == ["10:00"]
    # the second request must include the first tool's result
    last = client.requests[1]["messages"][-1]["content"][0]
    assert last["type"] == "tool_result" and last["tool_use_id"] == "toolu_check_availability"


def rules(config, clock):
    return Receptionist(config, RuleBackend(config, clock), clock=clock)


def test_rules_answers_facts_from_config_without_tools(config, clock):
    agent = rules(config, clock)
    assert "Monday: 08:00" in agent.respond("What are your hours?").text
    assert "1200 Example St" in agent.respond("Where are you located?").text
    assert "$120" in agent.respond("How much is a diagnostic?").text
    assert "5 miles" in agent.respond("Is there a shuttle?").text


def test_rules_books_across_several_turns(config, clock):
    agent = rules(config, clock)
    first = agent.respond("I'd like to book an oil change")
    assert "What day" in first.text
    second = agent.respond("Thursday")
    assert "10:00 AM" in second.text and agent.book.appointments == []
    third = agent.respond("2pm works")
    assert "name" in third.text
    final = agent.respond("This is Dana Lee, 303-555-0199")
    assert "booked for Thursday, December 10 at 2:00 PM" in final.text
    appt = agent.book.appointments[0]
    assert (appt.start, appt.name, appt.service) == ("14:00", "Dana Lee", "Oil change")


def test_rules_offers_alternatives_when_the_time_is_taken(config, clock):
    agent = rules(config, clock)
    agent.respond("Book me Thursday at 10am, my name is Sam Ortiz, 720-555-0110")
    other = rules(config, clock)
    other.book = agent.book
    other.toolbox.book = agent.book
    reply = other.respond("Can I schedule Thursday at 10am?")
    assert "10:00 AM isn't available" in reply.text and "11:00 AM" in reply.text


def test_rules_says_closed_on_weekends(config, clock):
    reply = rules(config, clock).respond("Can I book an appointment Saturday?")
    assert "closed on Saturday" in reply.text


def test_rules_takes_a_message_after_collecting_contact_details(config, clock):
    agent = rules(config, clock)
    assert "name" in agent.respond("Can someone call me back about my truck?").text
    reply = agent.respond("I'm Dana Lee, 303-555-0199")
    assert "passed your message" in reply.text
    saved = agent.toolbox.messages[0]
    assert saved["name"] == "Dana Lee" and "truck" in saved["message"]


def test_rules_escalates_and_admits_what_it_does_not_know(config, clock):
    agent = rules(config, clock)
    assert "not sure" in agent.respond("Do you sell tires for a 1962 tractor?").text
    reply = agent.respond("This is ridiculous, I want a refund")
    assert reply.handed_off is True and agent.toolbox.transfers


def test_rules_does_not_answer_a_different_question_from_the_faq(config, clock):
    agent = rules(config, clock)
    assert "not sure" in agent.respond("Do you work on motorcycles?").text
    assert "not sure" in agent.respond("Do you offer financing?").text
    assert "diesel" in rules(config, clock).respond("Do you work on diesel trucks?").text
