"""Business configuration: the only place facts about the business live."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from datetime import datetime, time, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import yaml

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
KEYS = ("name", "phone", "address", "timezone", "slot_minutes", "hours", "services", "faq",
        "escalate_when", "never_do", "tone", "booking_enabled", "max_days_ahead",
        "max_bookings_per_conversation", "fact_guard")
DEFAULT_TONE = "Friendly and brief."
_CLOSED = {"closed", "close", "off", "none", ""}
_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")

Clock = Callable[[], datetime]


class ConfigError(ValueError):
    """Raised when a business config is missing or malformed."""


@dataclass(frozen=True)
class Service:
    name: str
    price: str = ""


@dataclass(frozen=True)
class BusinessConfig:
    name: str
    phone: str
    address: str = ""
    timezone: str = "UTC"
    slot_minutes: int = 60
    hours: dict[str, tuple[time, time]] = field(default_factory=dict)
    services: tuple[Service, ...] = ()
    faq: tuple[tuple[str, str], ...] = ()
    escalate_when: tuple[str, ...] = ()
    never_do: tuple[str, ...] = ()
    tone: str = DEFAULT_TONE
    booking_enabled: bool = True
    max_days_ahead: int = 60
    max_bookings_per_conversation: int = 2
    fact_guard: bool = True

    def hours_for(self, weekday: int) -> tuple[time, time] | None:
        """Opening and closing time for a weekday (0 = Monday), or None if closed."""
        return self.hours.get(DAYS[weekday])

    def service_names(self) -> list[str]:
        return [s.name for s in self.services]


# --------------------------------------------------------------------------
# Time: everything is reckoned in the business's own zone
# --------------------------------------------------------------------------

def _zone(name: str) -> tzinfo:
    try:
        return ZoneInfo(name)
    except Exception:
        if name.upper() == "UTC":  # works even where no timezone database is installed
            return timezone.utc
        raise ConfigError(
            f"timezone: {name!r} is not a known timezone; use a name like "
            "'America/Denver' (on Windows this also needs 'pip install tzdata')"
        ) from None


def business_now_aware(config: BusinessConfig, clock: Clock | None = None) -> datetime:
    """The current moment in the business's zone, with the zone attached.

    `clock` is for tests and replays. A clock that returns a naive datetime is
    taken to be business-local wall time already; an aware one is converted.
    """
    zone = _zone(config.timezone)
    if clock is None:
        return datetime.now(zone)
    moment = clock()
    return moment.replace(tzinfo=zone) if moment.tzinfo is None else moment.astimezone(zone)


def business_now(config: BusinessConfig, clock: Clock | None = None) -> datetime:
    """Business-local wall time as a naive datetime, which is what the calendar compares."""
    return business_now_aware(config, clock).replace(tzinfo=None)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

def _hint(key: Any, allowed: tuple[str, ...]) -> str:
    close = difflib.get_close_matches(str(key), allowed, n=1, cutoff=0.5)
    return (f"did you mean {close[0]!r}?" if close
            else f"allowed fields: {', '.join(allowed)}")


def _check_keys(raw: dict[Any, Any], allowed: tuple[str, ...], where: str) -> None:
    for key in raw:
        if key not in allowed:
            raise ConfigError(f"{where}unknown field {key!r}; {_hint(key, allowed)}")


def _line(value: Any, where: str, default: str = "") -> str:
    """One line of text. A missing or null value is the default, never the word 'None'."""
    if value is None:
        return default
    if isinstance(value, (dict, list, tuple, bool)):
        raise ConfigError(f"{where}: expected a line of text, got {value!r}")
    return " ".join(str(value).split()) or default


def _items(value: Any, where: str) -> list[Any]:
    """A list. A single line on its own counts as a list of one."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        return [value] if value.strip() else []
    raise ConfigError(f"{where}: expected a list with one '- ' entry per item, got {value!r}")


def _lines(value: Any, where: str) -> tuple[str, ...]:
    out = (_line(item, f"{where}[{n}]") for n, item in enumerate(_items(value, where), 1))
    return tuple(line for line in out if line)


def _whole_number(raw: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = raw.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ConfigError(f"{key} must be a whole number between {low} and {high}, "
                          f"got {value!r}")
    return value


def _switch(raw: dict[str, Any], key: str, default: bool = True) -> bool:
    """A true/false field. 'yes' or 1 is refused so a typo cannot silently mean on."""
    value = raw.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} must be true or false, got {value!r}")
    return value


def _parse_time(value: Any, where: str) -> time:
    if isinstance(value, bool) or not isinstance(value, str):
        if isinstance(value, int):
            raise ConfigError(
                f"{where}: got the number {value!r} where a time was expected. YAML reads "
                "an unquoted 8:00 as a number, so quote times: ['08:00', '17:00']")
        raise ConfigError(f"{where}: expected a time like '08:00', got {value!r}")
    match = _HHMM.match(value.strip())
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        raise ConfigError(f"{where}: expected a time like '08:00', got {value!r}")
    return time(int(match[1]), int(match[2]))


def _parse_hours(raw: Any) -> dict[str, tuple[time, time]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("hours: expected one line per day, like mon: ['08:00', '17:00'], "
                          f"got {raw!r}")
    hours: dict[str, tuple[time, time]] = {}
    for day, span in raw.items():
        if day not in DAYS:
            raise ConfigError(f"hours: unknown day {day!r} (use {', '.join(DAYS)})")
        if span is None or span is False or (isinstance(span, str)
                                             and span.strip().lower() in _CLOSED):
            continue  # closed that day
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ConfigError(f"hours.{day}: expected [open, close] such as "
                              f"['08:00', '17:00'], or 'closed'; got {span!r}")
        opens, closes = (_parse_time(v, f"hours.{day}") for v in span)
        if opens >= closes:
            raise ConfigError(f"hours.{day}: opening time must be before closing time")
        hours[day] = (opens, closes)
    return hours


def _parse_services(raw: Any) -> tuple[Service, ...]:
    services = []
    for number, item in enumerate(_items(raw, "services"), 1):
        where = f"services[{number}]"
        if isinstance(item, dict):
            _check_keys(item, ("name", "price"), f"{where}: ")
            name = _line(item.get("name"), f"{where}.name")
            price = _line(item.get("price"), f"{where}.price")
        else:
            name, price = _line(item, where), ""
        if not name:
            raise ConfigError(f"services: each entry needs a name, got {item!r}")
        services.append(Service(name, price))
    return tuple(services)


def _parse_faq(raw: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(raw, str):
        raise ConfigError(f"faq: each entry needs 'q' and 'a', got {raw!r}")
    faq = []
    for number, item in enumerate(_items(raw, "faq"), 1):
        if not isinstance(item, dict):
            raise ConfigError(f"faq: each entry needs 'q' and 'a', got {item!r}")
        _check_keys(item, ("q", "a"), f"faq[{number}]: ")
        question = _line(item.get("q"), f"faq[{number}].q")
        answer = _line(item.get("a"), f"faq[{number}].a")
        if not question or not answer:
            raise ConfigError(f"faq: each entry needs 'q' and 'a', got {item!r}")
        faq.append((question, answer))
    return tuple(faq)


def parse_config(raw: dict[str, Any]) -> BusinessConfig:
    """Validate a raw mapping and turn it into a BusinessConfig."""
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping of fields, starting with 'name:'")
    _check_keys(raw, KEYS, "")
    name = _line(raw.get("name"), "name")
    phone = _line(raw.get("phone"), "phone")
    for key, value in (("name", name), ("phone", phone)):
        if not value:
            raise ConfigError(f"missing required field: {key}")

    zone = _line(raw.get("timezone"), "timezone", "UTC")
    _zone(zone)

    booking_enabled = _switch(raw, "booking_enabled")
    fact_guard = _switch(raw, "fact_guard")

    return BusinessConfig(
        name=name,
        phone=phone,
        address=_line(raw.get("address"), "address"),
        timezone=zone,
        slot_minutes=_whole_number(raw, "slot_minutes", 60, 5, 480),
        hours=_parse_hours(raw.get("hours")),
        services=_parse_services(raw.get("services")),
        faq=_parse_faq(raw.get("faq")),
        escalate_when=_lines(raw.get("escalate_when"), "escalate_when"),
        never_do=_lines(raw.get("never_do"), "never_do"),
        tone=_line(raw.get("tone"), "tone", DEFAULT_TONE),
        booking_enabled=booking_enabled,
        max_days_ahead=_whole_number(raw, "max_days_ahead", 60, 1, 730),
        max_bookings_per_conversation=_whole_number(raw, "max_bookings_per_conversation",
                                                    2, 1, 50),
        fact_guard=fact_guard,
    )


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses a key written twice instead of keeping the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                duplicate = key in seen
                seen.add(key)
            except TypeError:
                continue
            if duplicate:
                raise ConfigError(f"{key!r} is written more than once (line "
                                  f"{key_node.start_mark.line + 1}); keep one")
        return super().construct_mapping(node, deep)


def load_config(path: str | Path) -> BusinessConfig:
    """Load and validate a business config from a YAML file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except IsADirectoryError:
        raise ConfigError(f"{path} is a folder, not a config file") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{path} is not a UTF-8 text file; save it as UTF-8") from None
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from None
    try:
        raw = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise ConfigError("config is not valid YAML: " + " ".join(str(exc).split())) from None
    return parse_config(raw)
