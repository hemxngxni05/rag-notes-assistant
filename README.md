# Subject-Specific RAG Notes Assistant

A citation-grounded Retrieval-Augmented Generation (RAG) study assistant built with **FastAPI**, **FAISS**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, and **Streamlit**—answering questions strictly from uploaded lecture PDFs with inline page citations and two-layer abstention gating.

## Architecture & Engineering Highlights
- **Boundary-Aware PDF Ingestion (`app/services/pdf_processor.py`):** Repairs hyphenated line wraps across slide breaks, detects scanned image-only pages via empty-page tracking, deduplicates repeat uploads with SHA-256 content hashes (in `app/routes/documents.py`), and splits pages into overlapping word-boundary chunks (`800` chars / `150` overlap) tagged with `subject`, `filename`, and `page_number`.
- **Persistent Per-Subject Vector Search (`app/services/vector_store.py`):** Encodes chunks locally using `all-MiniLM-L6-v2` (384-dim unit-normalized embeddings) stored in FAISS `IndexFlatIP` (cosine similarity). Indexes are isolated per subject with staleness checks (`needs_reindex`) and automatic index cleanup on document deletion.
- **Two-Layer Abstention & Citation Grounding (`app/services/rag_service.py`):**
  - *Layer 1 (Vector Gate):* Blocks queries scoring below `MIN_SIMILARITY_SCORE` (`0.35`) before invoking the LLM, avoiding unnecessary API calls and hallucinations.
  - *Layer 2 (Strict Prompting):* Instructs the model to cite retrieved passages inline (`[S1]`, `[S2]`) and return a fixed refusal string when retrieved context is insufficient.
- **Provider-Agnostic LLM Wrapper:** Uses `httpx` directly with configurable `.env` settings supporting **Google Gemini** (`x-goog-api-key` header, `gemini-3.5-flash-lite` for low-latency Q&A), **Groq**, and **OpenAI-compatible** APIs, with explicit read timeouts.
- **Interactive UI & API Docs:** Streamlit frontend (`streamlit_app.py`) supports one-click PDF upload + indexing, per-subject chat history, tunable `top_k` / abstention sliders, and expandable source snippets, backed by auto-generated FastAPI Swagger UI at `/docs`.

## Tech Stack
- **Backend API:** Python 3.12, FastAPI, Uvicorn, Pydantic, `httpx`
- **RAG Pipeline:** `pypdf`, `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, NumPy
- **LLM Integration:** Google Gemini API (configurable to Groq / OpenAI-compatible endpoints)
- **Frontend UI:** Streamlit

## Evaluation Proof
Reproduce with `python scripts/eval_rag.py --with-llm` (or omit `--with-llm` for retrieval-only checks). Tested against `ERM.pdf` (`subject=dbms`, `17` indexed chunks, `top_k=3`, `min_score=0.35`):

```text
End-to-End RAG Eval | subject=dbms | top_k=3 | min_score=0.35

[1] PASS | abstained=False | cited=[5] | expected=[5] | What is the difference between a strong entity and a weak entity?
[2] PASS | abstained=False | cited=[11] | expected=[11, 9] | How do you show whether participation is required or optional between two entities?
[3] PASS | abstained=False | cited=[8] | expected=[8] | What is a relationship in an entity-relationship model?
[4] PASS | abstained=False | cited=[9] | expected=[9, 10] | What are the different degrees of a relationship type?
[5] PASS | abstained=False | cited=[15] | expected=[15] | How should you determine participation and cardinality in ternary diagrams?
[6] PASS | abstained=True | top=0.2265 | How does TCP three-way handshake work?
[7] PASS | abstained=True | top=0.2475 | What is B+ tree insertion splitting?
[8] PASS | abstained=True | top=0.189 | Explain Round Robin CPU scheduling.

Overall End-to-End Passed: 8/8
```

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `POST` | `/api/documents/upload` | Upload, validate, deduplicate (SHA-256), and chunk a PDF |
| `GET` | `/api/documents` | List ingested documents (optional `?subject=` filter) |
| `GET` | `/api/documents/{subject}/{doc_id}/chunks` | Paginated inspection of processed chunks |
| `DELETE` | `/api/documents/{subject}/{doc_id}` | Delete PDF, chunks, and clear stale vector index |
| `POST` | `/api/search/index/{subject}` | Build or rebuild the persistent FAISS index for a subject |
| `GET` | `/api/search/status/{subject}` | Check vector count and reindex status |
| `POST` | `/api/search` | Raw semantic retrieval with similarity scores |
| `POST` | `/api/chat` | Citation-grounded Q&A with similarity-threshold abstention |

## Run Locally

```bash
git clone https://github.com/hemxngxni05/rag-notes-assistant.git
cd rag-notes-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Create `.env` in the project root:

```env
MIN_SIMILARITY_SCORE=0.35
LLM_PROVIDER=gemini
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
LLM_BASE_URL=
```

Start the FastAPI backend and Streamlit UI in separate terminals:

```bash
# Terminal 1 (Backend + Swagger docs at http://localhost:8000/docs)
uvicorn app.main:app --reload --port 8000

# Terminal 2 (Frontend UI at http://localhost:8501)
streamlit run streamlit_app.py
```

Run the evaluation suite:

```bash
python scripts/eval_rag.py --with-llm
```