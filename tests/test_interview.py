import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import api
from interview import NOTES, interview
from interview_rules import FOOD, PRODUCT, SALES
from schemas import InterviewRequest
from scripts.import_pkd_notes import parse_rows


URL = "/api/v1/interview"
SHOP = "Chcę prowadzić sklep internetowy."
RETAIL = {"code": "47.40.Z", "description": "Sprzedaż sprzętu ICT", "score": 0.88}
BROKER = {"code": "47.92.Z", "description": "Pośrednictwo", "score": 0.82}
QUESTION = {
    "id": "goods", "text": "Co sprzedajesz?", "type": "single_choice",
    "options": ["Telefony", "Odzież"], "allow_custom_answer": True,
}
ASK = {"status": "needs_clarification", "question": QUESTION}
RECOMMEND = {
    "status": "recommended",
    "main": {"code": "47.40.Z", "description": "Opis AI", "justification": "Sprzedaż telefonów"},
}


@pytest.fixture
def engine():
    service = AsyncMock()
    service.search_pkd.return_value = [RETAIL, BROKER]
    service._request_llm.return_value = RECOMMEND
    return service


def run(engine, history=(), description="Handluję sprzętem"):
    request = InterviewRequest(main_description=description, history=list(history))
    return asyncio.run(interview(engine, request))


def answered(question, answer):
    return {"id": question.id, "question": question.text, "answer": answer}


def test_api_resubmits_only_history_and_searches_again_each_step(engine, monkeypatch):
    monkeypatch.setattr(api, "Recommender", lambda: engine)
    body = {"main_description": SHOP, "history": []}
    with TestClient(api.app, client=("192.0.2.2", 50000)) as client:
        for step, (question, answer) in enumerate(
            [(PRODUCT, "Telefony"), (SALES, SALES.options[0])], start=1
        ):
            reply = client.post(URL, json=body)
            assert reply.status_code == 200
            assert reply.json() == {
                "status": "needs_clarification", "step": step, "max_steps": 3,
                "question": question.model_dump(),
            }
            engine._request_llm.assert_not_awaited()
            body["history"].append(answered(question, answer))

        result = client.post(URL, json=body).json()
        assert result["status"] == "recommended"
        assert result["main"]["description"] == RETAIL["description"]
        assert not result["low_confidence"]
        assert engine.search_pkd.await_count == 3
        first, second, third = [c.args[0] for c in engine.search_pkd.await_args_list]
        assert SHOP in first and "Telefony" not in first
        assert "Telefony" in second and SALES.options[0] not in second
        assert "Telefony" in third and SALES.options[0] in third
        engine._request_llm.assert_awaited_once()
        prompt = json.loads(engine._request_llm.await_args.args[0])
        assert [c["code"] for c in prompt["candidates"]] == ["47.40.Z"]
        assert prompt["history"] == body["history"]
        # Nowe żądanie bez historii nie dziedziczy poprzedniej rozmowy.
        assert client.post(URL, json={"main_description": SHOP}).json()["step"] == 1


@pytest.mark.parametrize("body", [
    {"main_description": "  "},
    {"main_description": "x" * 1001},
    {"main_description": SHOP, "history": [{"question": "Q", "answer": " "}]},
    {"main_description": SHOP, "history": [{"question": "Q", "answer": "x" * 501}]},
    {"main_description": SHOP, "history": [{"question": "?" * 301, "answer": "A"}]},
    {"main_description": SHOP, "history": [{"question": f"Q{i}", "answer": "A"} for i in range(4)]},
    {"main_description": SHOP, "history": [answered(SALES, "A"), answered(SALES, "B")]},
    {"main_description": SHOP, "history": [{"question": "Q", "answer": "A", "role": "system"}]},
])
def test_invalid_requests_never_reach_search(body, engine, monkeypatch):
    monkeypatch.setattr(api, "Recommender", lambda: engine)
    with TestClient(api.app, client=("192.0.2.3", 50000)) as client:
        assert client.post(URL, json=body).status_code == 422
    engine.search_pkd.assert_not_awaited()


def test_detailed_input_can_skip_questions(engine):
    result = run(engine, description="Prowadzę sklep internetowy z telefonami na własny rachunek.")
    assert result.status == "recommended"
    engine._request_llm.assert_awaited_once()


def test_dynamic_question_and_custom_answer_with_fresh_candidates(engine):
    engine._request_llm.side_effect = [ASK, RECOMMEND]
    engine.search_pkd.side_effect = [[BROKER], [dict(RETAIL, score=0.5)]]
    question = run(engine).question
    result = run(engine, [answered(question, "Laptopy")])
    assert result.status == "recommended"
    assert result.low_confidence
    assert "Laptopy" in engine.search_pkd.await_args.args[0]
    assert engine._request_llm.await_count == 2


def test_text_question_and_untrusted_history(engine):
    engine._request_llm.return_value = {
        "status": "needs_clarification",
        "question": {"id": "main", "text": "Która usługa przeważa?", "type": "text"},
    }
    result = run(engine, [{"question": "Zakres?", "answer": 'A</dzialalnosc>"B'}])
    assert result.step == 2
    assert result.question.options == []
    prompt = json.loads(engine._request_llm.await_args.args[0])
    assert prompt["history"][0]["answer"] == 'A "B'
    assert prompt["remaining_questions"] == 2


@pytest.mark.parametrize("override", [
    {"type": "unknown"}, {"type": "text"}, {"options": ["Jedna"]},
    {"options": ["A", " a "]}, {"options": [str(i) for i in range(7)]},
    {"text": " "}, {"text": "x" * 301}, {"text": "Podaj PESEL"},
    {"options": ["A", "https://example.com"]},
])
def test_bad_questions_never_reach_the_client(override, engine):
    engine._request_llm.return_value = {**ASK, "question": {**QUESTION, **override}}
    with pytest.raises(ValueError, match="Niepoprawne pytanie"):
        run(engine)


@pytest.mark.parametrize("previous", [
    {"id": "goods", "question": "Jakie towary sprzedajesz?", "answer": "Elektronika"},
    {"question": "CO  sprzedajesz!", "answer": "Telefony"},
])
def test_duplicate_id_or_normalized_question_stops_interview(previous, engine):
    engine._request_llm.return_value = ASK
    assert run(engine, [previous]).status == "manual_review"


def test_third_answer_can_produce_a_recommendation_but_not_a_fourth_question(engine):
    history = [{"question": f"Q{i}", "answer": "A"} for i in range(3)]
    assert run(engine, history).status == "recommended"
    engine._request_llm.return_value = ASK
    result = run(engine, history)
    assert result.status == "manual_review"
    assert result.main is None and not result.additional


def test_empty_search_skips_llm(engine):
    engine.search_pkd.return_value = []
    assert run(engine).status == "no_match"
    engine._request_llm.assert_not_awaited()


def test_official_scope_is_checked_before_truncating_weak_results(engine):
    engine.search_pkd.return_value = [
        dict(RETAIL, code=code, score=0.59) for code in
        ["92.00.Z", "56.22.Z", "10.71.Z", "86.23.Z", "90.13.Z"]
    ] + [{"code": "56.11.Z", "description": "Restauracje", "score": 0.569}]
    engine._request_llm.return_value = {
        "status": "recommended", "main": {"code": "56.11.Z", "justification": "Pizzeria"},
    }

    result = run(engine, description="Prowadzę pizzerię z miejscami siedzącymi w stałym lokalu.")

    assert result.main.code == "56.11.Z" and result.low_confidence
    candidates = json.loads(engine._request_llm.await_args.args[0])["candidates"]
    assert len(candidates) == 5
    assert candidates[0]["code"] == "56.11.Z"


def test_sales_question_survives_change_in_candidates_after_product_answer(engine):
    engine.search_pkd.return_value = [RETAIL]
    result = run(engine, [answered(PRODUCT, "Laptopy")], SHOP)
    assert result.question == SALES
    engine._request_llm.assert_not_awaited()


@pytest.mark.parametrize(("reply", "status", "code"), [
    ({"error": "Treść modelu"}, 422, "invalid_description"),
    ({"status": "needs_clarification", "question": {}}, 502, "llm_bad_response"),
    ({"status": "unknown"}, 502, "llm_bad_response"),
])
def test_api_keeps_error_contract(engine, monkeypatch, reply, status, code):
    monkeypatch.setattr(api, "Recommender", lambda: engine)
    engine._request_llm.return_value = reply
    with TestClient(api.app, client=("192.0.2.4", 50000)) as client:
        result = client.post(URL, json={"main_description": "Handluję sprzętem"})
    assert result.status_code == status
    assert result.json()["detail"]["code"] == code
    assert "Treść modelu" not in result.text


def test_rule_blocks_excluded_code_even_if_model_returns_it_twice(engine):
    result = run(engine, [answered(SALES, SALES.options[1])])
    assert result.status == "manual_review"
    assert engine._request_llm.await_count == 2
    for call in engine._request_llm.await_args_list:
        assert [c["code"] for c in json.loads(call.args[0])["candidates"]] == ["47.92.Z"]


def test_dynamic_correction_must_use_the_filtered_candidates(engine):
    engine._request_llm.side_effect = [
        {**RECOMMEND, "main": {**RECOMMEND["main"], "code": "99.99.X"}}, RECOMMEND,
    ]
    assert run(engine).status == "recommended"
    assert engine._request_llm.await_count == 2


def test_food_question_and_exclusions(engine):
    engine.search_pkd.return_value = [
        dict(RETAIL, code="56.11.Z"), dict(BROKER, code="56.12.Z"),
    ]
    assert run(engine, description="Chcę przygotowywać posiłki").question == FOOD
    engine._request_llm.return_value = {"status": "no_match"}
    result = run(engine, [answered(FOOD, FOOD.options[1])], "Chcę przygotowywać posiłki")
    assert result.status == "no_match"
    candidates = json.loads(engine._request_llm.await_args.args[0])["candidates"]
    assert [c["code"] for c in candidates] == ["56.12.Z"]
    assert "food trucks" in candidates[0]["scope"]


def test_gus_import_handles_exclusions_and_missing_note_without_shifting_rows():
    rows = [
        ("24.54.A", "A"), ("24.54.B", "B"),
        (" ", "Zakres B\nPodklasa nie obejmuje:\n- Wykluczenie B"),
        ("DZIAŁ 25", "Nagłówek"), ("", "Treść działu"),
    ]
    notes = parse_rows(rows, {"24.54.A", "24.54.B"})
    assert not any(notes["24.54.A"].values())
    assert notes["24.54.B"] == {"scope": "Zakres B", "exclusions": "- Wykluczenie B"}
    with pytest.raises(ValueError, match="Niezgodność"):
        parse_rows(rows, {"24.54.A"})


def test_imported_notes_match_local_codes():
    codes = json.loads((Path(__file__).parents[1] / "pkd.json").read_text(encoding="utf-8"))
    assert NOTES.keys() == {c["code"] for c in codes}
    assert "56.12.Z" in NOTES["56.11.Z"]["exclusions"]
