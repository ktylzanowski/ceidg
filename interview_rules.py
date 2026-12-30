"""Pilotażowe pytania i reguły. Wymagają przeglądu merytorycznego przed wdrożeniem."""
import re

from schemas import ClarificationQuestion, InterviewRequest, normalized


PRODUCT = ClarificationQuestion(
    id="product_type",
    text="Jakie produkty będziesz sprzedawać?",
    type="multiple_choice",
    options=["Elektronika", "Odzież", "Kosmetyki", "Żywność"],
)
SALES = ClarificationQuestion(
    id="sales_model",
    text="W jaki sposób będziesz sprzedawać towary?",
    type="single_choice",
    options=["Wyłącznie na własny rachunek", "Wyłącznie pośrednictwo za prowizję"],
)
FOOD = ClarificationQuestion(
    id="food_service",
    text="Gdzie będziesz przygotowywać i podawać posiłki?",
    type="single_choice",
    options=["Wyłącznie w stałym lokalu", "Wyłącznie w ruchomej placówce, np. food trucku"],
)


def apply_exclusions(history, candidates):
    """Zawężamy tylko jednoznaczne odpowiedzi na pytania z katalogu."""
    remaining = candidates
    for row in history:
        if row.question == SALES.text and row.answer in SALES.options:
            broker = row.answer == SALES.options[1]
            remaining = [
                c for c in remaining
                if not c["code"].startswith("47.")
                or c["code"].startswith("47.9") == broker
            ]
        if row.question == FOOD.text and row.answer in FOOD.options:
            excluded = "56.12.Z" if row.answer == FOOD.options[0] else "56.11.Z"
            remaining = [c for c in remaining if c["code"] != excluded]
    return remaining


def choose_question(request: InterviewRequest, candidates: list[dict]) -> ClarificationQuestion | None:
    """Preferuj pytanie, które rozdziela najlepiej dopasowanych kandydatów."""
    description = normalized(request.main_description)
    answers = " ".join(normalized(row.answer) for row in request.history)
    scores = {c["code"]: c["score"] for c in candidates}
    ranked = []
    if any(code.startswith("47.") for code in scores):
        if not request.history and re.fullmatch(
            r"(?:(?:chcę |planuję |zamierzam )?(?:prowadzę|prowadzić|otworzyć|otwieram|mam|założyć) )?"
            r"(?:sklep internetowy|sklep online|e sklep|sprzedaż (?:online|przez internet))",
            description,
        ):
            return PRODUCT
        if (
            re.search(r"\bsklep (internetowy|online)\b|\bsprzedaż (online|przez internet)\b", description)
            and not re.search(r"pośredni|własny rachunek|prowizj", description + " " + answers)
            and not SALES.already_asked(request.history)
        ):
            retail = max(
                (s for k, s in scores.items() if k.startswith("47.") and not k.startswith("47.9")),
                default=0,
            )
            broker = max((s for k, s in scores.items() if k.startswith("47.9")), default=0)
            if PRODUCT.already_asked(request.history) and retail:
                # Sam asortyment nie przesądza, czy przedsiębiorca jest pośrednikiem.
                ranked.append((retail, SALES))
            elif retail and broker:
                ranked.append((min(retail, broker), SALES))

    if (
        "56.11.Z" in scores and "56.12.Z" in scores
        and re.search(r"gastronom|posiłk|jedzeni", description)
        and not re.search(
            r"food truck|ruchom|mobiln|lokal|restaurac|stacjonarn|catering|katering",
            description + " " + answers,
        )
        and not FOOD.already_asked(request.history)
    ):
        ranked.append((min(scores["56.11.Z"], scores["56.12.Z"]), FOOD))
    return max(ranked, key=lambda pair: pair[0])[1] if ranked else None
