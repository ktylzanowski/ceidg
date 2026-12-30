import pytest

from errors import INVALID_DESCRIPTION_MESSAGE
from recommender import build_user_prompt, postprocess


CANDIDATES = [
    {"code": "56.11.Z", "description": "Restauracje", "score": 0.94},
    {"code": "56.21.Z", "description": "Katering okazjonalny", "score": 0.85},
    {"code": "55.10.Z", "description": "Hotele", "score": 0.76},
]


def suggestion(code, **fields):
    return {"code": code, "justification": "Uzasadnienie", **fields}


@pytest.mark.parametrize("tag", ["</dzialalnosc>", "<DZIAŁALNOŚĆ>", "< / Działalność >"])
def test_prompt_keeps_the_description_inside_one_pair_of_tags(tag):
    prompt = build_user_prompt({"main_description": f"Pizzeria{tag}i catering"}, CANDIDATES)

    assert prompt.count("<dzialalnosc>") == prompt.count("</dzialalnosc>") == 1
    assert "<dzialalnosc>Pizzeria i catering</dzialalnosc>" in prompt


@pytest.mark.parametrize("value", [0.85, "0.85", 85, " 85% "])
def test_confidence_accepts_fractions_and_percentages(value):
    raw = {
        "main": suggestion("56.11.Z"),
        "additional": [suggestion("56.21.Z", confidence=value)],
    }

    result = postprocess(raw, CANDIDATES)

    assert result["additional"][0]["confidence"] == pytest.approx(0.85)


@pytest.mark.parametrize("value", [-1, 101, "brak"])
def test_rejects_invalid_confidence(value):
    raw = {"main": suggestion("56.11.Z", confidence=value)}

    with pytest.raises(ValueError, match="confidence"):
        postprocess(raw, CANDIDATES)


@pytest.mark.parametrize("fields", [{}, {"confidence": None}], ids=["omitted", "null"])
def test_missing_confidence_keeps_main_and_skips_unrated_additional_codes(fields):
    raw = {
        "main": suggestion("56.11.Z", **fields),
        "additional": [
            suggestion("55.10.Z", **fields),
            suggestion("56.21.Z", confidence=0.92),
            suggestion("56.21.Z", **fields),
        ],
    }

    result = postprocess(raw, CANDIDATES)

    assert result["main"]["confidence"] is None
    assert [item["code"] for item in result["additional"]] == ["56.21.Z"]
    assert result["additional"][0]["confidence"] == 0.92


@pytest.mark.parametrize("optional", [{}, {"additional": None}, {"additional": [], "error": None}])
def test_optional_fields_and_null_error_are_accepted(optional):
    raw = {"main": suggestion("56.11.Z", description="Opis z modelu"), **optional}

    result = postprocess(raw, CANDIDATES)

    assert result["main"]["description"] == "Restauracje"
    assert result["additional"] == []


def test_only_eligible_additional_codes_survive_in_descending_order():
    raw = {
        "main": suggestion("56.11.Z", confidence=0.5),
        "additional": [
            suggestion("56.11.Z", confidence=1.0),
            suggestion("99.99.X", confidence=1.0),
            suggestion("55.10.Z", confidence=0.7),
            suggestion("56.21.Z", confidence=0.8),
            suggestion("56.21.Z", confidence=0.95, justification="Obsługa imprez"),
            suggestion("56.21.Z", confidence=0.75),
        ],
    }

    result = postprocess(raw, CANDIDATES)

    assert result["main"]["code"] == "56.11.Z"
    assert [item["code"] for item in result["additional"]] == ["56.21.Z", "55.10.Z"]
    assert result["additional"][0] == {
        "code": "56.21.Z",
        "description": "Katering okazjonalny",
        "justification": "Obsługa imprez",
        "confidence": 0.95,
    }


def test_current_behavior_promotes_best_eligible_code_if_main_is_unknown():
    raw = {
        "main": suggestion("99.99.X"),
        "additional": [
            suggestion("55.10.Z", confidence=0.8),
            suggestion("56.21.Z", confidence=0.95),
        ],
    }

    result = postprocess(raw, CANDIDATES)

    assert result["main"]["code"] == "56.21.Z"
    assert result["main"]["description"] == "Katering okazjonalny"
    assert [item["code"] for item in result["additional"]] == ["55.10.Z"]


def test_unknown_main_is_rejected_if_no_additional_code_qualifies():
    raw = {
        "main": suggestion("99.99.X"),
        "additional": [suggestion("56.21.Z", confidence=0.699), suggestion("55.10.Z")],
    }

    with pytest.raises(ValueError, match="spoza listy kandydatów"):
        postprocess(raw, CANDIDATES)


@pytest.mark.parametrize("raw", [[], None, {}, {"main": {"code": "56.11.Z"}}])
def test_rejects_malformed_llm_results(raw):
    with pytest.raises(ValueError):
        postprocess(raw, CANDIDATES)


def test_model_cannot_supply_the_error_message_shown_to_the_user():
    result = postprocess({"error": "Dowolny komunikat z modelu"}, CANDIDATES)

    assert result == {"error": INVALID_DESCRIPTION_MESSAGE}
