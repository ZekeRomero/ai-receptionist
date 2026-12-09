"""Business configuration: the only place facts about the business live."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any

import yaml

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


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
    tone: str = "Friendly and brief."

    def hours_for(self, weekday: int) -> tuple[time, time] | None:
        """Opening and closing time for a weekday (0 = Monday), or None if closed."""
        return self.hours.get(DAYS[weekday])

    def service_names(self) -> list[str]:
        return [s.name for s in self.services]


def _parse_time(value: Any, where: str) -> time:
    try:
        hour, minute = str(value).split(":")
        return time(int(hour), int(minute))
    except (ValueError, TypeError):
        raise ConfigError(f"{where}: expected a time like '08:00', got {value!r}") from None


def parse_config(raw: dict[str, Any]) -> BusinessConfig:
    """Validate a raw mapping and turn it into a BusinessConfig."""
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")
    for key in ("name", "phone"):
        if not raw.get(key):
            raise ConfigError(f"missing required field: {key}")

    hours: dict[str, tuple[time, time]] = {}
    for day, span in (raw.get("hours") or {}).items():
        if day not in DAYS:
            raise ConfigError(f"hours: unknown day {day!r} (use {', '.join(DAYS)})")
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            raise ConfigError(f"hours.{day}: expected [open, close]")
        opens, closes = (_parse_time(v, f"hours.{day}") for v in span)
        if opens >= closes:
            raise ConfigError(f"hours.{day}: opening time must be before closing time")
        hours[day] = (opens, closes)

    slot = raw.get("slot_minutes", 60)
    if not isinstance(slot, int) or not 5 <= slot <= 480:
        raise ConfigError("slot_minutes must be a whole number between 5 and 480")

    services = []
    for item in raw.get("services") or []:
        if isinstance(item, str):
            services.append(Service(item))
        elif isinstance(item, dict) and item.get("name"):
            services.append(Service(str(item["name"]), str(item.get("price", ""))))
        else:
            raise ConfigError(f"services: each entry needs a name, got {item!r}")

    faq = []
    for item in raw.get("faq") or []:
        if not (isinstance(item, dict) and item.get("q") and item.get("a")):
            raise ConfigError(f"faq: each entry needs 'q' and 'a', got {item!r}")
        faq.append((str(item["q"]), str(item["a"])))

    return BusinessConfig(
        name=str(raw["name"]),
        phone=str(raw["phone"]),
        address=str(raw.get("address", "")),
        timezone=str(raw.get("timezone", "UTC")),
        slot_minutes=slot,
        hours=hours,
        services=tuple(services),
        faq=tuple(faq),
        escalate_when=tuple(str(x) for x in raw.get("escalate_when") or []),
        never_do=tuple(str(x) for x in raw.get("never_do") or []),
        tone=str(raw.get("tone", "Friendly and brief.")),
    )


def load_config(path: str | Path) -> BusinessConfig:
    """Load and validate a business config from a YAML file."""
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"config is not valid YAML: {exc}") from None
    return parse_config(raw)
