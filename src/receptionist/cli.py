"""Chat with the receptionist in a terminal, or summarise a call log.

    receptionist business.yaml [--backend claude] [--book book.json] [--log calls.jsonl]
    receptionist report calls.jsonl
"""
from __future__ import annotations

import argparse
import sys

from .agent import Receptionist
from .backends import BackendUnavailable, ClaudeBackend, RuleBackend
from .calendar import AppointmentBook
from .calllog import CallLog, CallLogError, read_log, summarize
from .config import ConfigError, load_config

EXIT_OK, EXIT_INVALID = 0, 2


def _one_line(exc: object) -> str:
    return " ".join(str(exc).split())


def _report(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="receptionist report",
                                     description="Summarise a call log written with --log.")
    parser.add_argument("log", help="a calls.jsonl file")
    args = parser.parse_args(argv)
    try:
        records = read_log(args.log)
    except CallLogError as exc:
        print(f"Log error: {_one_line(exc)}", file=sys.stderr)
        return EXIT_INVALID
    print(summarize(records))
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "report":
        return _report(argv[1:])

    parser = argparse.ArgumentParser(
        prog="receptionist", description="Chat with the receptionist in a terminal.",
        epilog="To summarise a call log: receptionist report calls.jsonl")
    parser.add_argument("config", help="path to a business YAML file")
    parser.add_argument("--backend", choices=["claude", "rules"], default="rules",
                        help="'claude' needs ANTHROPIC_API_KEY; 'rules' runs offline")
    parser.add_argument("--book", default=None, help="JSON file to store appointments in")
    parser.add_argument("--log", default=None,
                        help="append one JSON line about this call to this file")
    parser.add_argument("--show-tools", action="store_true", help="print each tool call")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        book = AppointmentBook(config, args.book)
        log = CallLog(args.log) if args.log else None
        backend = ClaudeBackend() if args.backend == "claude" else RuleBackend(config)
    except (ConfigError, CallLogError, BackendUnavailable) as exc:
        print(f"Config error: {_one_line(exc)}", file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:  # the SDK refusing to start, for example with no API key
        print(f"Config error: could not start the {args.backend} backend: "
              f"{_one_line(exc)}", file=sys.stderr)
        return EXIT_INVALID

    agent = Receptionist(config, backend, book)
    print(f"{config.name} receptionist ({args.backend} backend). Ctrl-D to hang up.\n")
    while True:
        try:
            line = input("caller> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        reply = agent.respond(line)
        if args.show_tools:
            for event in reply.tool_events:
                print(f"  [tool] {event.name}({event.args}) -> {event.result}")
        print(f"agent> {reply.text}\n")

    if agent.toolbox.messages:
        print(f"{len(agent.toolbox.messages)} message(s) left for staff.")
    if agent.toolbox.transfers:
        print(f"Handed off: {agent.toolbox.transfers[-1]}")
    if log is not None and agent.transcript():
        try:
            log.record(agent)
        except CallLogError as exc:
            print(f"Log error: {_one_line(exc)}", file=sys.stderr)
            return EXIT_INVALID
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
