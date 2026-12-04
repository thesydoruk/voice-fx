import pytest
from fastapi.testclient import TestClient

from voice_fx_server.app import create_app


@pytest.fixture()
def client():
    with TestClient(create_app(max_parallel=2)) as test_client:
        yield test_client
