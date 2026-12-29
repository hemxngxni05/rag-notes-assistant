from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.routes.chat import router as chat_router
from app.routes.documents import router as documents_router
from app.routes.search import router as search_router

app = FastAPI(
    title="Subject-Specific RAG Notes Assistant API",
    version="0.4.0",
    description="PDF ingestion, FAISS vector retrieval, and citation-grounded Q&A over subject lecture notes.",
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(chat_router)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/api/health", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "service": "Subject-Specific RAG Notes Assistant",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }