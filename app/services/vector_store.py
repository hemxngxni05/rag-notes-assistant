from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

import faiss
import numpy as np

from app.config import CHUNKS_DIR, EMBEDDING_MODEL_NAME, VECTORSTORE_DIR


@lru_cache(maxsize=1)
def _get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _index_paths(subject: str) -> tuple[Path, Path, Path]:
    index_dir = VECTORSTORE_DIR / subject
    return index_dir, index_dir / "index.faiss", index_dir / "metadata.json"


def _load_processed_data(subject: str) -> tuple[list[dict], list[str]]:
    subject_dir = CHUNKS_DIR / subject
    if not subject_dir.exists():
        return [], []

    chunks = []
    doc_ids = []
    for chunk_file in sorted(subject_dir.glob("*.json")):
        record = json.loads(chunk_file.read_text(encoding="utf-8"))
        doc_ids.append(record["doc_id"])
        chunks.extend(record.get("chunks", []))

    return chunks, sorted(doc_ids)


def _encode_texts(texts: list[str]) -> np.ndarray:
    model = _get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(embeddings, dtype=np.float32)


def build_subject_index(subject: str) -> dict:
    chunks, doc_ids = _load_processed_data(subject)
    if not chunks:
        raise FileNotFoundError(
            f"No processed chunks found for subject '{subject}'. Upload a PDF first."
        )

    texts = [chunk["text"] for chunk in chunks]
    vectors = _encode_texts(texts)
    dimension = int(vectors.shape[1])

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    index_dir, index_path, metadata_path = _index_paths(subject)
    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))

    updated_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "subject": subject,
        "model_name": EMBEDDING_MODEL_NAME,
        "dimension": dimension,
        "total_documents": len(doc_ids),
        "total_vectors": len(chunks),
        "doc_ids": doc_ids,
        "updated_at": updated_at,
        "chunks": chunks,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "subject": subject,
        "model_name": EMBEDDING_MODEL_NAME,
        "dimension": dimension,
        "total_documents": len(doc_ids),
        "total_vectors": len(chunks),
        "doc_ids": doc_ids,
        "updated_at": updated_at,
    }


def get_index_status(subject: str) -> dict:
    processed_chunks, processed_doc_ids = _load_processed_data(subject)
    _, index_path, metadata_path = _index_paths(subject)

    if not index_path.exists() or not metadata_path.exists():
        return {
            "subject": subject,
            "indexed": False,
            "processed_documents": len(processed_doc_ids),
            "processed_chunks": len(processed_chunks),
            "needs_reindex": len(processed_chunks) > 0,
        }

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    indexed_doc_ids = sorted(metadata.get("doc_ids", []))
    model_matches = metadata.get("model_name") == EMBEDDING_MODEL_NAME
    needs_reindex = (indexed_doc_ids != processed_doc_ids) or (not model_matches)

    return {
        "subject": subject,
        "indexed": True,
        "model_name": metadata.get("model_name"),
        "dimension": metadata.get("dimension"),
        "total_documents": metadata.get("total_documents", 0),
        "total_vectors": metadata.get("total_vectors", 0),
        "processed_documents": len(processed_doc_ids),
        "processed_chunks": len(processed_chunks),
        "updated_at": metadata.get("updated_at"),
        "needs_reindex": needs_reindex,
    }


def delete_subject_index(subject: str) -> bool:
    index_dir, index_path, metadata_path = _index_paths(subject)
    removed = False

    for path in (index_path, metadata_path):
        if path.exists():
            path.unlink(missing_ok=True)
            removed = True

    if index_dir.exists() and not any(index_dir.iterdir()):
        index_dir.rmdir()

    return removed


def search_subject_index(
    subject: str,
    query: str,
    top_k: int,
    min_score: float,
) -> dict:
    _, index_path, metadata_path = _index_paths(subject)
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"No vector index found for subject '{subject}'. Run POST /api/search/index/{subject} first."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_name") != EMBEDDING_MODEL_NAME:
        raise ValueError(
            "Stored index uses a different embedding model. Rebuild it via POST /api/search/index/{subject}."
        )

    index = faiss.read_index(str(index_path))
    chunks = metadata.get("chunks", [])
    if index.ntotal == 0 or not chunks:
        return {
            "subject": subject,
            "query": query,
            "model_name": EMBEDDING_MODEL_NAME,
            "total_indexed_chunks": 0,
            "results_count": 0,
            "results": [],
        }

    query_vector = _encode_texts([query])
    limit = min(top_k, int(index.ntotal))
    scores, indices = index.search(query_vector, limit)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        score_value = float(score)
        if score_value < min_score:
            continue

        chunk = chunks[idx]
        results.append(
            {
                "rank": len(results) + 1,
                "score": round(score_value, 4),
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "filename": chunk["filename"],
                "page_number": chunk["page_number"],
                "text": chunk["text"],
            }
        )

    return {
        "subject": subject,
        "query": query,
        "model_name": EMBEDDING_MODEL_NAME,
        "total_indexed_chunks": int(index.ntotal),
        "results_count": len(results),
        "results": results,
    }