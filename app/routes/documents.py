from datetime import datetime, timezone
import hashlib
import json
import re

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from app.config import (
    CHUNKS_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    UPLOAD_DIR,
)
from app.services.pdf_processor import (
    normalize_subject,
    process_pdf,
    sanitize_filename,
)
from app.services.vector_store import delete_subject_index

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def validate_doc_id(doc_id: str) -> str:
    cleaned = doc_id.strip().lower()
    if not re.fullmatch(r"[a-f0-9]{12}", cleaned):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")
    return cleaned


def build_summary(record: dict, already_ingested: bool) -> dict:
    return {
        "doc_id": record["doc_id"],
        "subject": record["subject"],
        "filename": record["filename"],
        "total_pages": record["total_pages"],
        "processed_pages": record["processed_pages"],
        "empty_pages": record["empty_pages"],
        "chunk_size": record["chunk_size"],
        "chunk_overlap": record["chunk_overlap"],
        "total_chunks": record["total_chunks"],
        "uploaded_at": record["uploaded_at"],
        "already_ingested": already_ingested,
    }


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    subject: str = Form("os"),
    chunk_size: int = Form(DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(DEFAULT_CHUNK_OVERLAP),
):
    raw_name = file.filename or ""
    if not raw_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    if chunk_size < 200 or chunk_size > 2000:
        raise HTTPException(
            status_code=400,
            detail="chunk_size must be between 200 and 2000 characters.",
        )

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be >= 0 and smaller than chunk_size.",
        )

    try:
        slug = normalize_subject(subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    data = await file.read(MAX_FILE_SIZE_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB limit.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File is not a valid PDF.")

    doc_id = hashlib.sha256(data).hexdigest()[:12]
    chunk_file = CHUNKS_DIR / slug / f"{doc_id}.json"

    if chunk_file.exists():
        existing = json.loads(chunk_file.read_text(encoding="utf-8"))
        summary = build_summary(existing, already_ingested=True)
        summary["sample_chunks"] = existing["chunks"][:2]
        return JSONResponse(status_code=200, content=summary)

    safe_name = sanitize_filename(raw_name)
    upload_dir = UPLOAD_DIR / slug
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = upload_dir / f"{doc_id}_{safe_name}"
    pdf_path.write_bytes(data)

    try:
        record = process_pdf(
            pdf_path=pdf_path,
            doc_id=doc_id,
            subject=slug,
            source_filename=safe_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Failed to process PDF.") from exc

    if record["total_chunks"] == 0:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail="No selectable text found. This PDF is likely scanned images without an embedded text layer.",
        )

    record["uploaded_at"] = datetime.now(timezone.utc).isoformat()
    chunk_file.parent.mkdir(parents=True, exist_ok=True)
    chunk_file.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = build_summary(record, already_ingested=False)
    summary["sample_chunks"] = record["chunks"][:2]
    return JSONResponse(status_code=201, content=summary)


@router.get("")
def list_documents(subject: str | None = Query(default=None)):
    if not CHUNKS_DIR.exists():
        return {"count": 0, "documents": []}

    target_dirs = []
    if subject is not None:
        try:
            slug = normalize_subject(subject)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        subject_dir = CHUNKS_DIR / slug
        if subject_dir.exists():
            target_dirs.append(subject_dir)
    else:
        target_dirs = [p for p in sorted(CHUNKS_DIR.iterdir()) if p.is_dir()]

    documents = []
    for directory in target_dirs:
        for chunk_file in sorted(directory.glob("*.json")):
            record = json.loads(chunk_file.read_text(encoding="utf-8"))
            documents.append(build_summary(record, already_ingested=True))

    return {"count": len(documents), "documents": documents}


@router.get("/{subject}/{doc_id}/chunks")
def get_document_chunks(
    subject: str,
    doc_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
):
    try:
        slug = normalize_subject(subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    valid_id = validate_doc_id(doc_id)
    chunk_file = CHUNKS_DIR / slug / f"{valid_id}.json"

    if not chunk_file.exists():
        raise HTTPException(status_code=404, detail="Document not found.")

    record = json.loads(chunk_file.read_text(encoding="utf-8"))
    return {
        "doc_id": record["doc_id"],
        "subject": record["subject"],
        "filename": record["filename"],
        "total_chunks": record["total_chunks"],
        "offset": offset,
        "limit": limit,
        "chunks": record["chunks"][offset : offset + limit],
    }


@router.delete("/{subject}/{doc_id}")
def delete_document(subject: str, doc_id: str):
    try:
        slug = normalize_subject(subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    valid_id = validate_doc_id(doc_id)
    chunk_file = CHUNKS_DIR / slug / f"{valid_id}.json"
    removed = False

    if chunk_file.exists():
        chunk_file.unlink(missing_ok=True)
        removed = True

    upload_dir = UPLOAD_DIR / slug
    if upload_dir.exists():
        for pdf_file in upload_dir.glob(f"{valid_id}_*.pdf"):
            pdf_file.unlink(missing_ok=True)
            removed = True

    if not removed:
        raise HTTPException(status_code=404, detail="Document not found.")

    index_cleared = delete_subject_index(slug)
    return {
    "deleted": True,
    "subject": slug,
    "doc_id": valid_id,
    "index_cleared": index_cleared,
    }