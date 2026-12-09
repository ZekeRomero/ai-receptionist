# AI Receptionist

An AI front desk for a small business. It answers questions about hours,
services and prices, books appointments, takes messages, and hands the caller
to a person when it should.

Everything it knows about a business comes from one YAML file, so setting it up
for a new shop means editing a config, not code.

This is a real session with the offline rule backend (`receptionist
examples/business.yaml --show-tools --book book.json --log calls.jsonl`, run on
Tuesday 2026-12-08), copied from the terminal without edits:

```
Front Range Auto Repair receptionist (rules backend). Ctrl-D to hang up.

caller> I want to book an oil change on Thursday at 10am
  [tool] check_availability({'date': '2026-12-10'}) -> {'date': '2026-12-10', 'weekday': 'Thursday', 'status': 'open', 'detail': 'times are available', 'closed': False, 'open_slots': ['08:00', '09:00', '10:00', '11:00', '12:00', '13:00', '14:00', '15:00', '16:00']}
agent> 10:00 AM on Thursday is open. What's your name and a good callback number?

caller> what are your hours?
agent> Our hours are:
- Monday: 08:00–17:00
- Tuesday: 08:00–17:00
- Wednesday: 08:00–17:00
- Thursday: 08:00–17:00
- Friday: 08:00–16:00
- Saturday: closed
- Sunday: closed

caller> My name is Dana Lee, 303-555-0199
  [tool] check_availability({'date': '2026-12-10'}) -> {'date': '2026-12-10', 'weekday': 'Thursday', 'status': 'open', 'detail': 'times are available', 'closed': False, 'open_slots': ['08:00', '09:00', '10:00', '11:00', '12:00', '13:00', '14:00', '15:00', '16:00']}
  [tool] book_appointment({'date': '2026-12-10', 'time': '10:00', 'name': 'Dana Lee', 'phone': '303-555-0199', 'service': 'Oil change'}) -> {'booked': True, 'date': '2026-12-10', 'time': '10:00', 'name': 'Dana Lee', 'service': 'Oil change'}
agent> You're booked for Thursday, December 10 at 10:00 AM, Dana Lee. See you then.

caller> My brakes just failed on the highway
  [tool] transfer_to_human({'reason': 'My brakes just failed on the highway'}) -> {'transferring': True, 'fallback_phone': '(303) 555-0142'}
agent> I'm connecting you with someone on the team now. If we get cut off, call (303) 555-0142.

caller> hello?
agent> You're being connected to a team member. If the call drops, reach us at (303) 555-0142.

caller> 
Handed off: My brakes just failed on the highway
```

## The idea behind the design

A language model is good at conversation and bad at being trusted with rules.
So the model handles the talking, and plain code enforces the things code can
enforce:

- **The model can't book outside the rules.** It can only ask. The appointment
  book checks every request and refuses a time that is taken, outside opening
  hours, off a slot boundary, in the past, or more than `max_days_ahead` days
  out (60 by default), even if the caller talks the model into trying. One
  conversation can book at most `max_bookings_per_conversation` appointments
  (2 by default).
- **No double-booking, within stated limits.** One slot holds one appointment.
  That holds across threads sharing one `AppointmentBook`, and across separate
  processes on the same machine sharing one `--book` file: every booking takes
  a lock, re-reads the file, checks the slot and writes the file atomically.
  It does not hold across machines or on network file systems, where advisory
  file locks are unreliable, and nothing stops a person editing the file by
  hand. See the notes at the top of `calendar.py`.
- **Facts come from the config, but that part is an instruction, not a lock.**
  Hours, prices and policies are put in the prompt, and the prompt tells the
  model to say "I don't know" and take a message otherwise. Nothing in the code
  checks the model's sentences, so a model can still state something wrong.
  That is what the scenario tests in
  [agent-evals](https://github.com/ZekeRomero/agent-evals) are for. The same
  goes for `never_do` and `escalate_when`: they are prompt text.
- **Tool calls can't crash the conversation.** Arguments are checked against
  each tool's schema before the tool runs, and `Toolbox.run` returns
  `{"error": ...}` for anything wrong or unexpected instead of raising. The
  model is told why and can offer something else.
- **Failures go to a person.** If the model call raises, returns an empty turn,
  or keeps calling tools without answering, the caller is handed to a human
  with a fixed line instead of an error.
- **After a hand-off, the AI stops.** Once `transfer_to_human` succeeds, any
  other tool call the model made in the same turn is not run, the turn ends
  with a fixed hand-off line, and the model is not called again for that
  conversation.
- **A business that doesn't book isn't booked.** With `booking_enabled: false`
  the booking tools are not given to the model and the toolbox refuses them.
- **Times are the business's local time.** "Now", today's date and which slots
  have passed are worked out in the config's `timezone` (an IANA name such as
  `America/Denver`, checked when the config loads), not the server's clock.
  Daylight-saving changes are handled by the timezone database for "now";
  slot times themselves are plain wall-clock times, so the hour that is
  skipped or repeated on a changeover night is not treated specially.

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
    └─▶ Toolbox (tools.py) ── checks and runs each tool call, returns a result or an error
             │
             └─▶ AppointmentBook (calendar.py) ── the rules: hours, slots, no double-booking
```

| File | Job |
| --- | --- |
| `config.py` | Loads and validates the business YAML; business-local time |
| `prompts.py` | Turns the config into the system prompt |
| `backends.py` | `ClaudeBackend` (Anthropic API) and `RuleBackend` (offline) |
| `tools.py` | The four tools, argument checking, and the code that runs them |
| `calendar.py` | Availability and booking rules; the locked JSON store |
| `agent.py` | The conversation and tool loop |
| `calllog.py` | One JSON line per call, and the summary report |
| `cli.py` | Terminal chat and `receptionist report` |

The four tools: `check_availability`, `book_appointment`, `take_message`,
`transfer_to_human`. `check_availability` says why a day has no times
(`status`: `closed`, `past`, `fully_booked` or `too_far_ahead`), so "we're
closed Saturday" and "that day has passed" are not both reported as "fully
booked".

## Run it

```bash
pip install -e .
receptionist examples/business.yaml --show-tools
```

That uses the offline rule backend, which needs no API key.

**The offline backend is for demos and plumbing tests only.** It is a keyword
matcher, not a model. It does not read `escalate_when` or `never_do` from the
config: it hands off on a fixed list of phrases (asking for a person, refunds
and complaints, a few emergency phrasings such as "my brakes just failed") and
enforces no never-do limit. A passing run against it shows that the config,
tools and booking rules are wired together. It shows nothing about whether a
model follows the owner's rules.

For the real thing, use Claude:

```bash
pip install -e '.[claude]'
export ANTHROPIC_API_KEY=...
receptionist examples/business.yaml --backend claude --show-tools
```

Set `RECEPTIONIST_MODEL` to choose a model.

Options:

- `--book data/book.json` keeps appointments between runs. Several
  receptionists on one machine can share the file (a `book.json.lock` file
  appears next to it).
- `--log calls.jsonl` appends one JSON line when the call ends: start and end
  time, caller turns, each tool call and whether it worked, bookings, messages
  taken, and whether and why the call was handed off. Callers' names, numbers
  and words are not written to the log.
- `receptionist report calls.jsonl` summarises a log. For the session above
  plus one call that left a message:

```
$ receptionist report calls.jsonl
Calls: 2
Caller turns: 7 (3.5 per call)
Bookings: 1
Messages taken: 1
Tool errors: 0
Hand-offs: 1 (50% of calls)
  asked for by the agent: 1
Hand-off reasons:
  1 x My brakes just failed on the highway
```

## Set it up for a business

Copy `examples/business.yaml` and change it:

```yaml
name: Front Range Auto Repair
phone: "(303) 555-0142"
timezone: America/Denver
slot_minutes: 60
hours:
  mon: ["08:00", "17:00"]
  sat: closed
services:
  - name: Oil change
    price: "$69"
escalate_when:
  - The caller is upset or asks for a manager
```

Optional switches: `booking_enabled` (default `true`), `max_days_ahead`
(default 60) and `max_bookings_per_conversation` (default 2).

`receptionist` checks the file before the conversation starts and exits with
status 2 and one line that says what to fix:

```
$ receptionist bad1.yaml
Config error: unknown field 'servces'; did you mean 'services'?
$ receptionist bad2.yaml
Config error: hours.mon: got the number 480 where a time was expected. YAML reads an unquoted 8:00 as a number, so quote times: ['08:00', '17:00']
$ receptionist bad3.yaml
Config error: timezone: 'Mountain time' is not a known timezone; use a name like 'America/Denver' (on Windows this also needs 'pip install tzdata')
```

The same goes for a file that is missing, is a folder, is not UTF-8 or is not
valid YAML, for a `--book` file that is corrupt or in the wrong shape (it is
left untouched), and for `--backend claude` without the `anthropic` package.
What it checks: required fields, unknown or repeated keys, field shapes, the
timezone name and that each day opens before it closes. It cannot check that
the facts are *true*; a wrong price loads fine.

## Use it from code

```python
from receptionist import CallLog, ClaudeBackend, Receptionist, load_config

config = load_config("examples/business.yaml")
agent = Receptionist(config, ClaudeBackend())

reply = agent.respond("Do you have anything Thursday morning?")
print(reply.text)
for event in reply.tool_events:
    print(event.name, event.args, event.result)

CallLog("calls.jsonl").record(agent)   # when the call ends
```

Any object with a `complete(system, messages, tools)` method works as a
backend, which is how the tests swap in a scripted model. Pass `clock=` to
`Receptionist` to pin the time in tests; a naive datetime is read as
business-local time.

`agent.transcript()` returns the call in order as plain records: what the
caller said, each tool call and its result, and every line the caller heard,
including the fail-safe line, the hand-off the agent makes on its own when it
fails (`internal: true`), replies after a hand-off, and tool calls that were
skipped because the call had already been handed off (`skipped: true`). It
does not include the system prompt.

## Tests

```bash
pip install -e '.[dev]'
pytest
```

158 tests cover config validation, the booking rules and the shared book
file, each tool, the agent loop, the call log and both backends.
`tests/test_regressions.py` has one test or group per bug found in review. A
few worth reading:

- `test_model_cannot_book_outside_hours_even_if_it_tries`
- `test_bug03_separate_processes_cannot_double_book_or_lose_bookings`
- `test_bug05_tool_calls_after_a_transfer_in_the_same_turn_do_not_run`
- `test_bug01_wrong_typed_tool_args_are_errors_not_crashes`
- `test_model_failure_hands_off_instead_of_crashing`

The Claude backend is tested against a stand-in for the Anthropic client, so
the tests check the request and response handling without calling the API. No
test in this repo calls a real model.

## Not built yet

- **Phone and SMS.** This is the conversation engine. It needs a voice or text
  layer (Twilio, for example) in front of it to take real calls.
- **A real calendar.** Appointments live in memory or a JSON file that is safe
  to share on one machine. Google Calendar or a booking system would replace
  `AppointmentBook`. There is no cancelling or rescheduling.
- **Staff notifications.** Messages and hand-offs are recorded on the toolbox
  and counted in the call log, but not sent anywhere. The hand-off itself is a
  flag and a spoken line; connecting the caller to a person is the telephony
  layer's job.
- **Checking what the model says.** Facts, `never_do` and `escalate_when` are
  prompt instructions. Only tool calls are enforced in code.
- **Windows.** The book file lock has a Windows code path that has not been
  run, and timezone names need the `tzdata` package there.
- **Measured behaviour with a model.** The offline backend proves the wiring.
  How well a model follows a given business's rules has to be measured with
  scenarios against that model.

## License

MIT
