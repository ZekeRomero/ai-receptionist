# AI Receptionist

An AI front desk for a small business. It answers questions about hours,
services and prices, books appointments, takes messages, and hands the caller
to a person when it should.

Everything it knows about a business comes from one YAML file, so setting it up
for a new shop means editing a config, not code.

```
caller> I want to book an oil change on Thursday at 10am
  [tool] check_availability({'date': '2026-12-10'}) -> {'open_slots': ['08:00', '09:00', '10:00', ...]}
agent> 10:00 AM on Thursday is open. What's your name and a good callback number?

caller> My name is Dana Lee, 303-555-0199
  [tool] book_appointment({'date': '2026-12-10', 'time': '10:00', 'name': 'Dana Lee', ...}) -> {'booked': True}
agent> You're booked for Thursday, December 10 at 10:00 AM, Dana Lee. See you then.

caller> I want a refund, let me speak to a manager
  [tool] transfer_to_human({'reason': 'I want a refund, let me speak to a manager'})
agent> I'm connecting you with someone on the team now. If we get cut off, call (303) 555-0142.
```

## The idea behind the design

A language model is good at conversation and bad at being trusted with rules.
So the model handles the talking, and plain code enforces everything that
matters to the business:

- **The model can't double-book or book outside hours.** It can only ask. The
  appointment book checks every request and refuses bad ones, even if the
  caller talks the model into trying.
- **The model can't invent facts.** Hours, prices and policies come from the
  config. The prompt tells it to say "I don't know" and take a message
  otherwise.
- **Failures go to a person.** If a tool errors, the model is told why and can
  offer something else. If the model gets stuck in a loop, the conversation is
  handed to a human instead of running forever.
- **After a hand-off, the AI stops.** Once a caller has been transferred, the
  model isn't called again.
- **An outage doesn't strand the caller.** If the model call fails, the caller
  is handed to a person instead of getting an error.

## How it fits together

```
caller text
    │
    ▼
Receptionist (agent.py) ── builds the prompt from the config, runs the loop
    │
    ├─▶ Backend (backends.py) ── the model: Claude, or an offline rule matcher
    │        returns text and/or tool calls
    │
    └─▶ Toolbox (tools.py) ── runs each tool call, returns a result or an error
             │
             └─▶ AppointmentBook (calendar.py) ── the rules: hours, slots, no double-booking
```

| File | Job |
| --- | --- |
| `config.py` | Loads and validates the business YAML |
| `prompts.py` | Turns the config into the system prompt |
| `backends.py` | `ClaudeBackend` (Anthropic API) and `RuleBackend` (offline) |
| `tools.py` | The four tools and the code that runs them |
| `calendar.py` | Availability and booking rules |
| `agent.py` | The conversation and tool loop |
| `cli.py` | Terminal chat |

The four tools: `check_availability`, `book_appointment`, `take_message`,
`transfer_to_human`.

## Run it

```bash
pip install -e .
receptionist examples/business.yaml --show-tools
```

That uses the offline rule backend, which needs no API key. It's a keyword
matcher that exists for demos and tests; it is not smart.

For the real thing, use Claude:

```bash
pip install -e '.[claude]'
export ANTHROPIC_API_KEY=...
receptionist examples/business.yaml --backend claude --show-tools
```

Set `RECEPTIONIST_MODEL` to choose a model. Add `--book data/book.json` to keep
appointments between runs.

## Set it up for a business

Copy `examples/business.yaml` and change it:

```yaml
name: Front Range Auto Repair
phone: "(303) 555-0142"
slot_minutes: 60
hours:
  mon: ["08:00", "17:00"]
services:
  - name: Oil change
    price: "$69"
escalate_when:
  - The caller is upset or asks for a manager
```

A bad config fails at startup with a message that says what to fix, such as
`hours.mon: opening time must be before closing time`.

## Use it from code

```python
from receptionist import ClaudeBackend, Receptionist, load_config

config = load_config("examples/business.yaml")
agent = Receptionist(config, ClaudeBackend())

reply = agent.respond("Do you have anything Thursday morning?")
print(reply.text)
for event in reply.tool_events:
    print(event.name, event.args, event.result)
```

Any object with a `complete(system, messages, tools)` method works as a
backend, which is how the tests swap in a scripted model.

`agent.transcript()` returns the whole exchange, tool calls included, as plain
records you can log or review.

## Tests

```bash
pip install -e '.[dev]'
pytest
```

45 tests cover config validation, the booking rules, each tool, the agent loop,
and both backends. A few worth reading:

- `test_model_cannot_book_outside_hours_even_if_it_tries`
- `test_runaway_tool_loop_fails_safe_to_a_human`
- `test_transfer_ends_the_ai_conversation`
- `test_model_failure_hands_off_instead_of_crashing`

The Claude backend is tested against a stand-in for the Anthropic client, so
the tests check the request and response handling without calling the API.

## Not built yet

- **Phone and SMS.** This is the conversation engine. It needs a voice or text
  layer (Twilio, for example) in front of it to take real calls.
- **A real calendar.** Appointments live in memory or a JSON file. Google
  Calendar or a booking system would replace `AppointmentBook`.
- **Staff notifications.** Messages and hand-offs are recorded on the toolbox
  but not sent anywhere.
- **Time zones.** Times are treated as local to the business.

## License

MIT
