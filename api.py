import logging
from collections.abc import Awaitable
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from errors import INVALID_DESCRIPTION_MESSAGE, classify_error
from interview import interview
from recommender import Recommender
from schemas import InterviewRequest, InterviewResult

logger = logging.getLogger("pkd")


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.recommender = Recommender()
    yield
    await app.state.recommender.close()


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="PKD Recommender", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
router_v1 = APIRouter(prefix="/api/v1")


class RecommendRequest(BaseModel):
    main_description: str = Field(max_length=1000)


async def _run(operation: Awaitable[dict | InterviewResult]):
    try:
        result = await operation
    except Exception as e:
        err = classify_error(e)
        if err is None:
            raise
        # Wyjątki walidacji mogą zawierać opis, historię lub treść zwróconą przez model.
        logger.error("Błąd przetwarzania zapytania (%s, %s)", err.code, type(e).__name__)
        raise _error(*err)

    if isinstance(result, dict) and "error" in result:
        raise _error(422, "invalid_description", INVALID_DESCRIPTION_MESSAGE)
    return result


@app.post(
    "/api/recommend",
    deprecated=True,
    description="Dla nowych integracji użyj POST /api/v1/recommend.",
)
@router_v1.post("/recommend")
@limiter.shared_limit("10/minute", scope="recommend")
async def recommend(request: Request, req: RecommendRequest):
    if not req.main_description.strip():
        raise _error(400, "empty_description", "Opis działalności nie może być pusty.")
    engine: Recommender = request.app.state.recommender
    return await _run(engine.recommend({"main_description": req.main_description}))


@router_v1.post("/interview", response_model=InterviewResult)
@limiter.shared_limit("10/minute", scope="recommend")
async def interview_step(request: Request, req: InterviewRequest):
    """Analizuje opis i historię. Zwraca jedno pytanie, rekomendację lub brak rozstrzygnięcia."""
    return await _run(interview(request.app.state.recommender, req))


app.include_router(router_v1)
