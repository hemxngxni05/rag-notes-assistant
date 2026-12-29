from fastapi import APIRouter, HTTPException
import httpx
from pydantic import BaseModel, Field

from app.config import DEFAULT_TOP_K, MIN_SIMILARITY_SCORE
from app.services.pdf_processor import normalize_subject
from app.services.rag_service import answer_question

router = APIRouter(prefix="/api/chat", tags=["RAG Chat"])


class ChatRequest(BaseModel):
    subject: str = Field(default="dbms", min_length=1)
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10)
    min_score: float = Field(default=MIN_SIMILARITY_SCORE, ge=-1.0, le=1.0)


@router.post("")
def chat_with_notes(payload: ChatRequest):
    question = payload.question.strip()
    if len(question) < 2:
        raise HTTPException(
            status_code=400, detail="Question must contain at least 2 characters."
        )

    try:
        slug = normalize_subject(payload.subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return answer_question(
            subject=slug,
            question=question,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM API error ({exc.response.status_code}).",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502, detail=f"Failed to reach LLM provider: {exc}"
        ) from exc