import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from ollama import ResponseError
from tenacity import wait_none

import api
import recommender
from cli import print_result
from errors import INVALID_DESCRIPTION_MESSAGE


ANSWERS = {"main_description": "Prowadzę pizzerię"}
MATCH = {"code": "56.11.Z", "description": "Restauracje", "score": 0.6}


@pytest.fixture
def engine(monkeypatch):
    # Podmieniamy wyłącznie granice systemu. Wyszukiwanie i walidacja działają jak w API.
    monkeypatch.setattr(recommender, "SentenceTransformer", Mock())
    monkeypatch.setattr(recommender, "AsyncQdrantClient", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(recommender, "AsyncClient", Mock(return_value=AsyncMock()))
    monkeypatch.setattr(recommender.Recommender._request_llm.retry, "wait", wait_none())
    return recommender.Recommender()


def response(content):
    return SimpleNamespace(message=SimpleNamespace(content=content))


def recommendation(code):
    return response(json.dumps({"main": {"code": code, "justification": "Pasuje do opisu"}}))


def user_prompt(engine):
    messages = engine.llm.chat.await_args.kwargs["messages"]
    return next(message["content"] for message in messages if message["role"] == "user")


def test_recommend_encodes_description_and_filters_rounded_search_scores(engine):
    engine.embedder.encode.return_value.tolist.return_value = [0.6, 0.8]
    engine.qdrant.query_points.return_value = SimpleNamespace(points=[
        SimpleNamespace(payload={"code": "56.11.Z", "description": "Restauracje"}, score=0.5999),
        SimpleNamespace(payload={"code": "55.10.Z", "description": "Hotele"}, score=0.599),
    ])
    engine.llm.chat.return_value = recommendation("56.11.Z")

    result = asyncio.run(engine.recommend(ANSWERS))

    engine.embedder.encode.assert_called_once_with(
        "Działalność: Prowadzę pizzerię", normalize_embeddings=True
    )
    engine.qdrant.query_points.assert_awaited_once_with(
        collection_name=recommender.COLLECTION_NAME, query=[0.6, 0.8], limit=20
    )
    engine.llm.chat.assert_awaited_once()
    prompt = user_prompt(engine)
    assert "56.11.Z: Restauracje (score: 0.6)" in prompt
    assert "55.10.Z" not in prompt
    assert result["main"]["description"] == "Restauracje"
    assert result["low_confidence"] is False


def test_search_failure_stops_recommendation_before_calling_ollama(engine):
    engine.qdrant.query_points.side_effect = ConnectionError("Qdrant offline")

    with pytest.raises(ConnectionError, match="Qdrant offline"):
        asyncio.run(engine.recommend(ANSWERS))

    engine.llm.chat.assert_not_awaited()


def test_correction_uses_the_same_filtered_candidates_and_accepts_a_valid_main(engine):
    candidates = [MATCH, {"code": "55.10.Z", "description": "Hotele", "score": 0.59}]
    engine.llm.chat.side_effect = [recommendation("55.10.Z"), recommendation("56.11.Z")]

    result = asyncio.run(engine.ask_llm(ANSWERS, candidates))

    assert result["main"]["code"] == "56.11.Z"
    assert result["low_confidence"] is False
    first, correction = engine.llm.chat.await_args_list
    first_prompt = first.kwargs["messages"][1]["content"]
    corrected_prompt = correction.kwargs["messages"][1]["content"]
    assert corrected_prompt.startswith(first_prompt)
    assert "spoza listy" in corrected_prompt[len(first_prompt):]
    assert "55.10.Z" not in corrected_prompt


@pytest.mark.parametrize("endpoint", ["/api/v1/recommend", "/api/recommend"])
def test_api_and_cli_request_clarification_instead_of_promoting_additional_code(
    engine, monkeypatch, capsys, endpoint
):
    monkeypatch.setattr(api, "Recommender", lambda: engine)
    engine.qdrant.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(payload=MATCH, score=MATCH["score"])]
    )
    engine.llm.chat.return_value = response(json.dumps({
        "main": {"code": "99.99.X", "justification": "Błędny kod"},
        "additional": [{"code": "56.11.Z", "justification": "Pizzeria", "confidence": 1}],
    }))

    with TestClient(api.app) as client:
        reply = client.post(endpoint, json=ANSWERS)

    assert reply.status_code == 200
    result = reply.json()
    assert result["status"] == "needs_clarification"
    assert result["main"] is None
    assert result["additional"] == []
    assert "Doprecyzuj" in result["message"]
    assert engine.llm.chat.await_count == 2
    engine.qdrant.query_points.assert_awaited_once()

    print_result(result)
    output = capsys.readouterr().out
    assert result["message"] in output
    assert "KOD GŁÓWNY" not in output


def test_connection_error_during_correction_retries_only_the_correction(engine):
    engine.llm.chat.side_effect = [
        recommendation("99.99.X"), ConnectionError(), recommendation("99.99.X"),
    ]

    result = asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    assert result["status"] == "needs_clarification"
    original, correction, retry = engine.llm.chat.await_args_list
    assert correction != original
    assert retry == correction


def test_malformed_correction_remains_a_technical_error(engine):
    engine.llm.chat.side_effect = [recommendation("99.99.X"), response("not JSON")]

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    assert engine.llm.chat.await_count == 2


def test_weak_matches_send_only_the_first_five_and_flag_the_result(engine):
    candidates = [
        {"code": f"01.1{i}.Z", "description": f"Opis {i}", "score": 0.5 - i / 100}
        for i in range(6)
    ]
    engine.llm.chat.return_value = recommendation(candidates[0]["code"])

    result = asyncio.run(engine.ask_llm(ANSWERS, candidates))

    prompt = user_prompt(engine)
    assert all(item["code"] in prompt for item in candidates[:5])
    assert candidates[5]["code"] not in prompt
    assert result["low_confidence"] is True


def test_invalid_description_returns_only_the_standard_error(engine):
    engine.llm.chat.return_value = response('{"error": "Błędny opis"}')

    result = asyncio.run(engine.ask_llm(ANSWERS, []))

    assert result == {"error": INVALID_DESCRIPTION_MESSAGE}


def test_transient_failures_are_retried_until_success(engine):
    engine.llm.chat.side_effect = [
        ConnectionError(),
        ResponseError("Service unavailable", status_code=503),
        recommendation("56.11.Z"),
    ]

    result = asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    assert result["main"]["code"] == "56.11.Z"
    assert engine.llm.chat.await_count == 3


def test_connection_error_is_propagated_after_three_attempts(engine):
    engine.llm.chat.side_effect = ConnectionError("Offline")

    with pytest.raises(ConnectionError, match="Offline"):
        asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    assert engine.llm.chat.await_count == 3


def test_missing_model_is_not_retried(engine):
    engine.llm.chat.side_effect = ResponseError("Model not found", status_code=404)

    with pytest.raises(ResponseError):
        asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    engine.llm.chat.assert_awaited_once()


def test_invalid_json_is_not_retried(engine):
    engine.llm.chat.return_value = response("to nie jest JSON")

    with pytest.raises(json.JSONDecodeError):
        asyncio.run(engine.ask_llm(ANSWERS, [MATCH]))

    engine.llm.chat.assert_awaited_once()
