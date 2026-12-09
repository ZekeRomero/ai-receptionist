from datetime import time

import pytest

from receptionist import ConfigError, load_config
from receptionist.config import parse_config


def test_example_config_loads(config):
    assert config.name == "Front Range Auto Repair"
    assert config.hours_for(0) == (time(8), time(17))
    assert config.hours_for(5) is None  # Saturday: closed
    assert "Oil change" in config.service_names()


@pytest.mark.parametrize("raw, message", [
    ({"phone": "1"}, "name"),
    ({"name": "A", "phone": "1", "hours": {"funday": ["08:00", "17:00"]}}, "unknown day"),
    ({"name": "A", "phone": "1", "hours": {"mon": ["17:00", "08:00"]}}, "before closing"),
    ({"name": "A", "phone": "1", "hours": {"mon": ["8am", "5pm"]}}, "expected a time"),
    ({"name": "A", "phone": "1", "slot_minutes": 0}, "slot_minutes"),
    ({"name": "A", "phone": "1", "faq": [{"q": "only a question"}]}, "faq"),
    ("not a mapping", "mapping"),
])
def test_bad_configs_are_rejected_with_a_clear_message(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
