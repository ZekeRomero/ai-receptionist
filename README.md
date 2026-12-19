# AI Receptionist

[![tests](https://github.com/ZekeRomero/ai-receptionist/actions/workflows/tests.yml/badge.svg)](https://github.com/ZekeRomero/ai-receptionist/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An AI front desk for a small business. It answers questions about hours,
services and prices, books appointments, takes messages, and hands the caller
to a person when it should. It is aimed at shops that lose calls because
nobody is free to pick up, such as auto repair shops, dental offices and
home-services trades.

Everything it knows about a business comes from one YAML file, so setting it up
for a new shop means editing a config, not code. The model does the talking;
plain code enforces the booking rules, checks every price and time in a reply
against the config, and hands the caller to a person when anything fails.

## Try it in a minute (no API key)

```bash
git clone https://github.com/ZekeRomero/ai-receptionist
cd ai-receptionist
python -m venv .venv && source .venv/bin/activate
pip install -e .
receptionist examples/business.yaml --show-tools
```

Type as the caller and press Ctrl-D to hang up. This runs the offline rule
backend, a keyword matcher for demos; to use Claude, see
[Run it with Claude](#run-it-with-claude).

Related projects: [agent-evals](https://github.com/ZekeRomero/agent-evals)
runs scripted conversations against this agent and gates releases on the pass
rate, and [smb-agent-kit](https://github.com/ZekeRomero/smb-agent-kit) turns
an owner's intake questionnaire into this project's `business.yaml`, test
scenarios and a rollout plan.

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
- **Prices and times in a reply are checked; other facts are an instruction.**
  Hours, prices and policies are put in the prompt, and the prompt tells the
  model to say "I don't know" and take a message otherwise. On top of that, the
  fact guard (below) checks every money amount and clock time in a reply
  against the config and this call's tool results before the caller hears it.
  Everything else the model says (policies, services, promises) is still only
  prompt text, and so are `never_do` and `escalate_when`. That is what the
  scenario tests in [agent-evals](https://github.com/ZekeRomero/agent-evals)
  are for.
- **Tool calls can't crash the conversation.** Arguments are checked against
  each tool's schema before the tool runs, and `Toolbox.run` returns
  `{"error": ...}` for anything wrong or unexpected instead of raising. The
  model is told why and can offer something else.
- **Failures go to a person.** If the model call raises, returns an empty turn,
  or keeps calling tools without answering, the caller is handed to a human
  with a fixed line instead of an error. A response cut off at `max_tokens`, a
  refusal, or any `stop_reason` the code does not know is treated the same way:
  its text is not spoken and its tool calls are not run.
- **A slow or busy API doesn't hang the call.** Each request has a timeout (30 s
  by default) and at most two retries with exponential backoff, only for the
  errors the API documents as retryable (429, 500-series, 529, connection
  failures), honouring `retry-after` up to a cap. The SDK's own retries are
  switched off so the two policies do not multiply.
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

```mermaid
flowchart TD
    caller([caller text]) --> agent["Receptionist (agent.py)<br/>builds the prompt, runs the loop"]
    agent -->|system, history, tools| backend["Backend (backends.py)<br/>ClaudeBackend: timeout, retries,<br/>stop_reason check, history cap<br/>or RuleBackend (offline)"]
    backend -->|text and/or tool calls| agent
    agent -->|tool call| toolbox["Toolbox (tools.py)<br/>argument checks, never raises"]
    toolbox --> book["AppointmentBook (calendar.py)<br/>hours, slots, no double-booking"]
    toolbox -->|result or error| agent
    agent -->|final text| guard{"fact guard (factguard.py)<br/>every $ amount and time backed?"}
    guard -->|yes| reply([reply to caller])
    guard -->|no, first time| agent
    guard -->|no, again| fallback(["fixed 'let me take a message' reply"])
    agent --> log[("CallLog (calllog.py)<br/>one JSON line per call")]
```

### What is enforced in code, and what is only asked of the model

| Rule | Where it lives | Can the model break it? |
| --- | --- | --- |
| Bookings only in open hours, on slot boundaries, not in the past, not too far ahead | `calendar.py` | No |
| One appointment per slot (threads and processes on one machine) | `calendar.py` lock | No |
| At most `max_bookings_per_conversation` bookings | `tools.py` | No |
| Tool arguments match the schema | `tools.py` | No, a bad call gets an error back |
| No booking tools when `booking_enabled: false` | `tools.py` | No |
| Nothing runs after a hand-off; hand-off line is fixed text | `agent.py` | No |
| Model failures, empty turns, `max_tokens`, refusals, unknown stop reasons go to a person | `agent.py`, `backends.py` | No |
| Every `$` amount / "N dollars" and clock time in a reply is backed by the config, a tool result or (times only) the caller | `factguard.py` | Not in the forms it recognises; see its limits below |
| Other facts (policies, services offered, what is included) are true | prompt | Yes |
| `never_do` limits | prompt | Yes |
| `escalate_when` hand-off rules | prompt | Yes |
| Caller text can't change the rules | prompt | Yes |

| File | Job |
| --- | --- |
| `config.py` | Loads and validates the business YAML; business-local time |
| `prompts.py` | Turns the config into the system prompt |
| `backends.py` | `ClaudeBackend` (Anthropic API, with timeout, retries, stop-reason checks and a history cap) and `RuleBackend` (offline) |
| `tools.py` | The four tools, argument checking, and the code that runs them |
| `calendar.py` | Availability and booking rules; the locked JSON store |
| `agent.py` | The conversation and tool loop, token usage, applying the fact guard |
| `factguard.py` | Finds money amounts and clock times in a reply and checks each one has a source |
| `calllog.py` | One JSON line per call, and the summary report |
| `cli.py` | Terminal chat and `receptionist report` |

The four tools: `check_availability`, `book_appointment`, `take_message`,
`transfer_to_human`. `check_availability` says why a day has no times
(`status`: `closed`, `past`, `fully_booked` or `too_far_ahead`), so "we're
closed Saturday" and "that day has passed" are not both reported as "fully
booked".

## Run it with Claude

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

Set `RECEPTIONIST_MODEL` to choose a model (the default is
`claude-sonnet-5-5`). From code, `ClaudeBackend` also takes `timeout`
(seconds, default 30), `max_retries` (default 2), `backoff` and `max_backoff`
(0.5 s doubling, capped at 8 s) and `max_history_messages` (default 40). The
history cap only ever cuts just before something the caller said, so a tool
call is never sent without its result; the agent keeps the full history
either way.

Options:

- `--book data/book.json` keeps appointments between runs. Several
  receptionists on one machine can share the file (a `book.json.lock` file
  appears next to it).
- `--log calls.jsonl` appends one JSON line when the call ends: start and end
  time, caller turns, each tool call and whether it worked, bookings, messages
  taken, whether and why the call was handed off, token usage (`usage`:
  `input_tokens`, `output_tokens`, cache counts when the API reports them, and
  `model_calls`), and any replies the fact guard blocked (`fact_guard`: the
  amount or time and whether the model rewrote it or the fallback was used).
  Callers' names, numbers and words are not written to the log. Logs written
  before these fields existed still load in `receptionist report`.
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

## The fact guard

Before a reply goes to the caller, `factguard.py` pulls out every money amount
and clock time in it and checks that each one has a source:

- **Money**: amounts written with a `$` (`$69`, `$1,250.50`) or followed by
  "dollars"/"bucks". Backed if it appears in a service price or FAQ answer, or
  in a tool result from this call. An amount the caller said does not count,
  so "it's $5, right?" cannot be confirmed into a price.
- **Times**: `10am`, `10:30 p.m.`, `14:00`, `noon`. Backed if it is an opening
  or closing time, appears in a FAQ answer or a tool result (open slots, a
  booked time), or the caller said it ("6:30pm isn't open" is fine). A time
  like `2:00` with no am/pm matches either half of the day.

If anything is unbacked, the reply is not sent and is dropped from the
history. The model is asked once more, with an added instruction naming the
values it may not state. If that reply also fails, the caller hears a fixed
line offering to take a message. Each blocked value goes in the call log. Set
`fact_guard: false` in the config to switch it off.

It does **not** catch: numbers in words ("sixty-nine dollars"), bare numbers
("we open at 8"), the unsigned end of a range ("$50 to 100"), cents,
percentages, dates, durations, or anything that is not a number. It checks
that a value exists in a source, not that it is used correctly: a real price
attached to the wrong service passes. Text the model says alongside a tool
call (such as "let me check") is not checked. It is a backstop for the most
damaging inventions, not proof that a reply is true.

A real run, offline: a stand-in backend answers "How much is a tune-up?"
with "A tune-up is $45.", then, after the correction, "Sorry, I meant $40.".
The script prints the reply, `agent.fact_guard_events`, and the record
`CallLog.record` returns. Output, unedited:

```
I want to make sure I give you the right information. Can I take your name and number so someone from the team can call you back?
[{'kind': 'money', 'value': '$45', 'action': 'regenerated'}, {'kind': 'money', 'value': '$40', 'action': 'fallback'}]
```

and the call-log line it wrote:

```json
{"business": "Front Range Auto Repair", "started": "2026-12-08T09:30:00-07:00", "ended": "2026-12-08T09:30:00-07:00", "turns": 1, "tool_calls": [], "bookings": 0, "messages": 0, "handed_off": false, "handoff_kind": null, "handoff_reason": null, "usage": {"model_calls": 2}, "fact_guard": [{"kind": "money", "value": "$45", "action": "regenerated"}, {"kind": "money", "value": "$40", "action": "fallback"}]}
```

`receptionist report` over that log plus one offline call adds a line:

```
Calls: 2
Caller turns: 3 (1.5 per call)
Bookings: 0
Messages taken: 0
Tool errors: 0
Hand-offs: 0 (0% of calls)
Fact-guard blocks: 2 (1 fell back to taking a message)
```

With the Claude backend the report also shows `Tokens: N in, M out over K
model calls`. That line comes from the API's `usage` field and has only been
exercised against a stand-in client.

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

Optional switches: `booking_enabled` (default `true`), `fact_guard` (default
`true`), `max_days_ahead` (default 60) and `max_bookings_per_conversation`
(default 2).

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
print(reply.usage)              # e.g. {"input_tokens": 1150, "output_tokens": 52, "model_calls": 2}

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

216 tests cover config validation, the booking rules and the shared book
file, each tool, the agent loop, the call log, both backends, the Claude
backend's retries, stop reasons, history cap and usage capture
(`tests/test_robustness.py`), and the fact guard (`tests/test_factguard.py`).
`tests/test_regressions.py` has one test or group per bug found in review. A
few worth reading:

- `test_model_cannot_book_outside_hours_even_if_it_tries`
- `test_bug03_separate_processes_cannot_double_book_or_lose_bookings`
- `test_bug05_tool_calls_after_a_transfer_in_the_same_turn_do_not_run`
- `test_bug01_wrong_typed_tool_args_are_errors_not_crashes`
- `test_model_failure_hands_off_instead_of_crashing`

The Claude backend is tested against a stand-in for the Anthropic client, so
the tests check the request and response handling without calling the API. No
test in this repo calls a real model, and the retry, timeout and usage code
has not been run against the real API: the stand-in mimics the error and
response shapes in Anthropic's public docs.

## Not built yet

- **Phone and SMS.** This is the conversation engine. It needs a voice or text
  layer (Twilio, for example) in front of it to take real calls. An SMS webhook
  adapter (`receptionist serve-sms`) is planned but not built.
- **A real calendar.** Appointments live in memory or a JSON file that is safe
  to share on one machine. Google Calendar or a booking system would replace
  `AppointmentBook`. There is no cancelling or rescheduling, no dated
  closures or holidays, and every service takes exactly one slot.
- **A live check against the real model.** There is no script yet that runs a
  fixed set of conversations against Claude and records results and token
  usage, and no CI job for it. (CI runs the test suite on Python 3.10, 3.12
  and 3.13, and a gitleaks secret scan over the full history.)
- **Staff notifications.** Messages and hand-offs are recorded on the toolbox
  and counted in the call log, but not sent anywhere. The hand-off itself is a
  flag and a spoken line; connecting the caller to a person is the telephony
  layer's job.
- **Checking the rest of what the model says.** The fact guard covers money
  amounts and clock times. Other facts, `never_do` and `escalate_when` are
  prompt instructions.
- **Windows.** The book file lock has a Windows code path that has not been
  run, and timezone names need the `tzdata` package there.
- **Measured behaviour with a model.** The offline backend proves the wiring.
  How well a model follows a given business's rules has to be measured with
  scenarios against that model.

## License

MIT
