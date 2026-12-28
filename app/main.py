from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.responses import RedirectResponse

app = FastAPI(
    title="Subject-Specific RAG Notes Assistant API",
    version="0.1.0",
    description="PDF ingestion, vector retrieval, and citation-grounded Q&A over subject lecture notes.",
)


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