"""Chat with the receptionist in a terminal."""
from __future__ import annotations

import argparse
import sys

from .agent import Receptionist
from .backends import ClaudeBackend, RuleBackend
from .calendar import AppointmentBook
from .config import ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="receptionist", description=__doc__)
    parser.add_argument("config", help="path to a business YAML file")
    parser.add_argument("--backend", choices=["claude", "rules"], default="rules",
                        help="'claude' needs ANTHROPIC_API_KEY; 'rules' runs offline")
    parser.add_argument("--book", default=None, help="JSON file to store appointments in")
    parser.add_argument("--show-tools", action="store_true", help="print each tool call")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    backend = ClaudeBackend() if args.backend == "claude" else RuleBackend(config)
    agent = Receptionist(config, backend, AppointmentBook(config, args.book))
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
