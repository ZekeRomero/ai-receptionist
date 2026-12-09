from datetime import datetime
from pathlib import Path

import pytest

from receptionist import AppointmentBook, load_config

EXAMPLE = Path(__file__).parent.parent / "examples" / "business.yaml"
NOW = datetime(2026, 12, 8, 9, 30)  # a Tuesday morning


@pytest.fixture
def config():
    return load_config(EXAMPLE)


@pytest.fixture
def clock():
    return lambda: NOW


@pytest.fixture
def book(config):
    return AppointmentBook(config)
