import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from recommender import LLMResult


MAX_QUESTIONS = 3
QuestionId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Option = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


class InterviewAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: QuestionId | None = None
    question: QuestionText
    answer: str = Field(min_length=1, max_length=500)


class InterviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    main_description: str = Field(min_length=1, max_length=1000)
    history: list[InterviewAnswer] = Field(default_factory=list, max_length=MAX_QUESTIONS)

    @model_validator(mode="after")
    def unique_questions(self) -> Self:
        ids = [row.id.casefold() for row in self.history if row.id]
        texts = {normalized(row.question) for row in self.history}
        if len(set(ids)) != len(ids) or len(texts) != len(self.history):
            raise ValueError("Powtórzone pytanie w historii")
        return self


class ClarificationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: QuestionId
    text: QuestionText
    type: Literal["single_choice", "multiple_choice", "text"]
    options: list[Option] = Field(default_factory=list, max_length=6)
    allow_custom_answer: bool = True

    @model_validator(mode="after")
    def valid_question(self) -> Self:
        if self.type == "text":
            if self.options:
                raise ValueError("Pytanie otwarte nie może zawierać opcji")
        elif len(self.options) < 2:
            raise ValueError("Pytanie zamknięte wymaga co najmniej dwóch opcji")
        if len({normalized(v) for v in self.options}) != len(self.options):
            raise ValueError("Powtórzone opcje")
        for value in [self.text, *self.options]:
            if not normalized(value) or re.search(
                r"https?://|www\.|[<>@]|\b(PESEL|NIP|REGON|e-?mail|hasło|numer telefonu|adres zamieszkania)\b",
                value, re.I,
            ):
                raise ValueError("Niedozwolona treść pytania")
        return self

    def already_asked(self, history: list[InterviewAnswer]) -> bool:
        return any(
            (row.id or "").casefold() == self.id.casefold()
            or normalized(row.question) == normalized(self.text)
            for row in history
        )


class QuestionResult(BaseModel):
    status: Literal["needs_clarification"] = "needs_clarification"
    question: ClarificationQuestion
    step: int = Field(ge=1, le=MAX_QUESTIONS)
    max_steps: int = MAX_QUESTIONS


class RecommendationResult(LLMResult):
    status: Literal["recommended"] = "recommended"
    low_confidence: bool


class NoRecommendation(BaseModel):
    status: Literal["manual_review", "no_match"]
    message: str
    main: None = None
    additional: list = Field(default_factory=list, max_length=0)


InterviewResult = Annotated[
    QuestionResult | RecommendationResult | NoRecommendation, Field(discriminator="status")
]
