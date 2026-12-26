from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def sample_csv_bytes():
    return (Path(__file__).parent / "fixtures" / "returns.csv").read_bytes()


@pytest.fixture
def client():
    return TestClient(create_app(Settings()))


@pytest.fixture
def fast_client():
    return TestClient(create_app(replace(Settings(), default_min_observations=2)))
