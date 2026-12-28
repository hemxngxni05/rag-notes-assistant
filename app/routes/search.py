from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import DEFAULT_TOP_K
from app.services.pdf_processor import normalize_subject
from app.services.vector_store import (
    build_subject_index,
    get_index_status,
    search_subject_index,
)

router = APIRouter(prefix="/api/search", tags=["Search & Retrieval"])


class SearchRequest(BaseModel):
    subject: str = Field(default="dbms", min_length=1)
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=-1.0, le=1.0)


@router.post("/index/{subject}")
def index_subject(subject: str):
    try:
        slug = normalize_subject(subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return build_subject_index(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to build vector index: {exc}"
        ) from exc


@router.get("/status/{subject}")
def index_status(subject: str):
    try:
        slug = normalize_subject(subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return get_index_status(slug)


@router.post("")
def search_notes(payload: SearchRequest):
    query = payload.query.strip()
    if len(query) < 2:
        raise HTTPException(
            status_code=400, detail="Query must contain at least 2 characters."
        )

    try:
        slug = normalize_subject(payload.subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return search_subject_index(
            subject=slug,
            query=query,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Search failed: {exc}"
        ) from exc