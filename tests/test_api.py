from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import api


V1 = "/api/v1/recommend"
LEGACY = "/api/recommend"
BODY = {"main_description": "Prowadzę pizzerię"}


@pytest.fixture
def engine(monkeypatch):
    service = AsyncMock()
    service.recommend.return_value = {
        "main": {"code": "56.11.Z", "description": "Restauracje", "justification": "Pizzeria"},
        "additional": [],
        "low_confidence": False,
    }
    monkeypatch.setattr(api, "Recommender", lambda: service)
    return service


@pytest.mark.parametrize("endpoint", [V1, LEGACY])
def test_recommendation_contract(endpoint, engine):
    with TestClient(api.app, follow_redirects=False) as client:
        reply = client.post(endpoint, json=BODY)
        empty = client.post(endpoint, json={"main_description": "  "})

    assert reply.status_code == 200
    assert reply.json() == engine.recommend.return_value
    assert empty.status_code == 400
    assert empty.json()["detail"]["code"] == "empty_description"
    engine.recommend.assert_awaited_once_with(BODY)


def test_recommendation_and_interview_paths_share_the_same_ip_limit(engine):
    with TestClient(api.app, client=("192.0.2.1", 50000)) as client:
        for endpoint in [V1, LEGACY] * 5:
            assert client.post(endpoint, json=BODY).status_code == 200
        assert client.post(V1, json=BODY).status_code == 429
        assert client.post(LEGACY, json=BODY).status_code == 429
        assert client.post("/api/v1/interview", json=BODY).status_code == 429

    assert engine.recommend.await_count == 10
    engine.search_pkd.assert_not_awaited()


def test_openapi_marks_only_the_legacy_path_as_deprecated():
    paths = api.app.openapi()["paths"]
    assert paths[LEGACY]["post"]["deprecated"] is True
    assert not paths[V1]["post"].get("deprecated", False)
