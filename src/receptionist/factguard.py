"""Output-side fact guard: a reply may only state money amounts and clock times it can back up.

The prompt already tells the model not to guess prices or times, but a prompt is
a request, not a check. This module is the check, for the two kinds of fact that
can be recognised in text reliably and that hurt most when invented: a price and
a time of day.

A value in a reply is *backed* when it appears in one of these:

- the business config: service prices, FAQ answers, opening and closing times;
- a tool result from this conversation (open slots, a booked time, ...);
- for clock times only, something the caller said ("is 6:30pm open?" may be
  echoed back). Money the caller says is not accepted, so "it's $5, right?"
  cannot be confirmed into a fact.

What it does not catch, on purpose or for lack of a reliable rule: spelled-out
numbers ("sixty-nine dollars"), bare numbers ("we open at 8"), the second end of
a range written without a sign ("$50 to 100"), cents, percentages, dates,
durations, addresses and phone numbers, and every claim that is not a number
(policies, services offered, promises). It checks that a value exists in a
source, not that it is used correctly: a real price attached to the wrong
service passes.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Iterator

from .config import BusinessConfig

FALLBACK_REPLY = ("I want to make sure I give you the right information. Can I take "
                  "your name and number so someone from the team can call you back?")

_MONEY_SIGN = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?")
_MONEY_WORD = re.compile(r"\b(\d+)(?:\.(\d{1,2}))?\s*(?:dollars?|bucks|usd)\b", re.I)
_TIME_12 = re.compile(r"\b(\d{1,2})(?::([0-5]\d))?\s*([ap])\.?\s?m\b", re.I)
_TIME_24 = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_TIME_WORD = re.compile(r"\b(noon|midnight)\b", re.I)


def _money_matches(text: str) -> Iterator[tuple[str, Decimal]]:
    for pattern in (_MONEY_SIGN, _MONEY_WORD):
        for match in pattern.finditer(text):
            whole = match.group(1).replace(",", "")
            cents = (match.group(2) or "0").ljust(2, "0")
            yield match.group(0).strip(), Decimal(f"{whole}.{cents}")


def _time_matches(text: str) -> Iterator[tuple[str, frozenset[int]]]:
    """Each clock time as (the words used, the minutes after midnight it may mean).

    Matches are blanked out as they are found so '10:30 pm' is not read a second
    time as the 24-hour '10:30'. A 24-hour-looking time from 1:00 to 12:59 with
    no am/pm may mean either half of the day, so both readings are kept.
    """
    for match in _TIME_WORD.finditer(text):
        yield match.group(0), frozenset({720 if match.group(1).lower() == "noon" else 0})
    for match in _TIME_12.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if 1 <= hour <= 12:
            hour = hour % 12 + (12 if match.group(3).lower() == "p" else 0)
            yield match.group(0).strip(), frozenset({hour * 60 + minute})
    text = _TIME_12.sub(" ", text)
    for match in _TIME_24.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2))
        readings = {hour * 60 + minute}
        if 1 <= hour <= 12:
            readings.add((hour % 12 + 12) * 60 + minute)
        yield match.group(0), frozenset(readings)


def extract_money(text: str) -> list[Decimal]:
    """Money amounts written with a $ sign or the word 'dollars', in order found."""
    return [value for _, value in _money_matches(text)]


def extract_times(text: str) -> list[set[int]]:
    """Clock times, each as the set of minutes-after-midnight it could mean."""
    return [set(readings) for _, readings in _time_matches(text)]


def _strings(value: Any) -> Iterator[str]:
    """Every string inside a decoded JSON value, so tool results are searched field by field."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _tool_result_texts(history: list[dict[str, Any]]) -> Iterator[str]:
    for message in history:
        if message["role"] != "user" or not isinstance(message["content"], list):
            continue
        for block in message["content"]:
            if block.get("type") != "tool_result":
                continue
            content = block.get("content", "")
            try:
                yield from _strings(json.loads(content))
            except (TypeError, ValueError):
                yield from _strings(content)


def allowed_facts(config: BusinessConfig,
                  history: list[dict[str, Any]]) -> tuple[set[Decimal], set[int]]:
    """The money amounts and clock times (minutes after midnight) a reply may state."""
    config_texts = [s.price for s in config.services] + [a for _, a in config.faq]
    tool_texts = list(_tool_result_texts(history))
    caller_texts = [m["content"] for m in history
                    if m["role"] == "user" and isinstance(m["content"], str)]

    money = {value for text in config_texts + tool_texts for value in extract_money(text)}
    times = {t.hour * 60 + t.minute for span in config.hours.values() for t in span}
    for text in config_texts + tool_texts + caller_texts:
        for _, readings in _time_matches(text):
            times |= readings
    return money, times


def unsupported(text: str, money: set[Decimal], times: set[int]) -> list[dict[str, str]]:
    """Each money amount or clock time in `text` that no allowed source backs."""
    found = [{"kind": "money", "value": raw} for raw, value in _money_matches(text)
             if value not in money]
    found += [{"kind": "time", "value": raw} for raw, readings in _time_matches(text)
              if not readings & times]
    return found


def correction(violations: list[dict[str, str]]) -> str:
    """The extra system instruction for the one regeneration after a blocked reply."""
    values = ", ".join(v["value"] for v in violations)
    return ("\n# Correction\nYour last draft reply was not sent because it stated "
            f"{values}, which does not appear in the facts above or in any tool result. "
            "Reply again without stating any price or time you cannot point to. If you "
            "don't know, say so and offer to take a message.\n")
