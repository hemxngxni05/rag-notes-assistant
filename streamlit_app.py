import os
import re

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=90.0, write=15.0, pool=10.0)


def normalize_subject_key(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return slug[:50] or "dbms"


def extract_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
        if detail:
            return str(detail)
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text[:250]}"


def api_get(base_url: str, path: str, params: dict | None = None) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.get(f"{base_url}{path}", params=params)
        if response.status_code >= 400:
            return False, extract_error(response)
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, f"Cannot reach backend at {base_url}: {exc}"


def api_post_json(base_url: str, path: str, payload: dict | None = None) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.post(f"{base_url}{path}", json=payload)
        if response.status_code >= 400:
            return False, extract_error(response)
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, f"Cannot reach backend at {base_url}: {exc}"


def api_delete(base_url: str, path: str) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.delete(f"{base_url}{path}")
        if response.status_code >= 400:
            return False, extract_error(response)
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, f"Cannot reach backend at {base_url}: {exc}"


def api_upload_pdf(
    base_url: str,
    filename: str,
    content: bytes,
    subject: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[bool, dict | str]:
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT) as client:
            response = client.post(
                f"{base_url}/api/documents/upload",
                files={"file": (filename, content, "application/pdf")},
                data={
                    "subject": subject,
                    "chunk_size": str(chunk_size),
                    "chunk_overlap": str(chunk_overlap),
                },
            )
        if response.status_code >= 400:
            return False, extract_error(response)
        return True, response.json()
    except httpx.HTTPError as exc:
        return False, f"Cannot reach backend at {base_url}: {exc}"


def render_assistant_details(msg: dict) -> None:
    if msg.get("abstained"):
        score_text = msg.get("top_score")
        threshold = msg.get("min_score")
        if score_text is not None:
            st.caption(
                f"Abstained — top similarity score: {score_text:.4f} (threshold: {threshold:.2f})"
            )
        else:
            st.caption("Abstained — insufficient evidence in uploaded notes.")
        return

    meta_parts = []
    if msg.get("top_score") is not None:
        meta_parts.append(f"Top score: {msg['top_score']:.4f}")
    if msg.get("model_used"):
        meta_parts.append(f"Model: {msg['model_used']}")
    if meta_parts:
        st.caption(" | ".join(meta_parts))

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"Cited sources ({len(citations)})"):
            for cite in citations:
                st.markdown(
                    f"**[{cite['tag']}] {cite['filename']} — Page {cite['page_number']}** "
                    f"(score: `{cite['score']:.4f}`)"
                )
                st.text(cite["excerpt"])

    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"All retrieved chunks ({len(sources)})"):
            for src in sources:
                st.markdown(
                    f"**[{src['tag']}] {src['filename']} — Page {src['page_number']}** "
                    f"(score: `{src['score']:.4f}`)"
                )
                st.text(src["text"])


st.set_page_config(
    page_title="RAG Notes Assistant",
    page_icon="📚",
    layout="wide",
)

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}

with st.sidebar:
    st.header("Notes & Retrieval")

    base_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL).strip().rstrip("/")
    health_ok, health_data = api_get(base_url, "/api/health")
    if health_ok:
        st.success("Backend online")
    else:
        st.error(f"Backend offline: {health_data}")

    raw_subject = st.text_input("Subject", value="dbms", help="Example: dbms, os, cn")
    subject = normalize_subject_key(raw_subject)

    st.divider()
    st.subheader("Upload PDF")
    uploaded_file = st.file_uploader("Choose a text-based lecture PDF", type=["pdf"])
    with st.expander("Chunking options"):
        chunk_size = st.number_input("Chunk size", min_value=200, max_value=2000, value=800, step=50)
        chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=1000, value=150, step=25)

    if st.button("Upload & Index PDF", use_container_width=True, disabled=uploaded_file is None):
        if uploaded_file is not None:
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                with st.spinner("Extracting, chunking, and building FAISS index..."):
                    ok, upload_res = api_upload_pdf(
                        base_url=base_url,
                        filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        subject=subject,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    if not ok:
                        st.error(upload_res)
                    else:
                        idx_ok, idx_res = api_post_json(base_url, f"/api/search/index/{subject}")
                        if not idx_ok:
                            st.warning(f"Uploaded, but indexing failed: {idx_res}")
                        else:
                            status_note = "Already ingested" if upload_res.get("already_ingested") else "Uploaded"
                            st.success(
                                f"{status_note} {upload_res['filename']} "
                                f"({upload_res['total_chunks']} chunks). "
                                f"Index vectors: {idx_res['total_vectors']}."
                            )

    st.divider()
    st.subheader(f"Documents ({subject})")
    if health_ok:
        status_ok, status_data = api_get(base_url, f"/api/search/status/{subject}")
        if status_ok:
            if status_data.get("indexed"):
                st.caption(
                    f"Indexed vectors: {status_data.get('total_vectors', 0)} | "
                    f"Needs reindex: {'Yes' if status_data.get('needs_reindex') else 'No'}"
                )
            else:
                st.caption("No vector index built yet.")

            if status_data.get("needs_reindex"):
                if st.button("Rebuild Index", use_container_width=True):
                    with st.spinner("Rebuilding FAISS index..."):
                        re_ok, re_res = api_post_json(base_url, f"/api/search/index/{subject}")
                        if re_ok:
                            st.success(f"Rebuilt index ({re_res['total_vectors']} vectors).")
                            st.rerun()
                        else:
                            st.error(re_res)

        docs_ok, docs_data = api_get(base_url, "/api/documents", params={"subject": subject})
        if docs_ok:
            documents = docs_data.get("documents", [])
            if not documents:
                st.caption("No PDFs uploaded for this subject yet.")
            for doc in documents:
                col_name, col_del = st.columns([4, 1])
                with col_name:
                    st.markdown(f"**{doc['filename']}**")
                    st.caption(f"{doc['total_pages']} pages | {doc['total_chunks']} chunks")
                with col_del:
                    if st.button("Del", key=f"del_{subject}_{doc['doc_id']}"):
                        del_ok, del_res = api_delete(
                            base_url, f"/api/documents/{subject}/{doc['doc_id']}"
                        )
                        if del_ok:
                            st.rerun()
                        else:
                            st.error(del_res)

    st.divider()
    st.subheader("Search Thresholds")
    top_k = st.slider("Top-k chunks", min_value=1, max_value=8, value=3)
    min_score = st.slider("Abstention threshold", min_value=0.0, max_value=0.8, value=0.35, step=0.05)

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.chat_histories[subject] = []
        st.rerun()

st.title("Subject-Specific RAG Notes Assistant")
st.caption(f"Active subject: **{subject}** | Answers strictly from uploaded PDFs with page citations.")

history = st.session_state.chat_histories.setdefault(subject, [])

for message in history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_assistant_details(message)

prompt = st.chat_input(f"Ask a question from your {subject.upper()} notes...")

if prompt:
    history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching notes and generating grounded answer..."):
            ok, data = api_post_json(
                base_url,
                "/api/chat",
                payload={
                    "subject": subject,
                    "question": prompt,
                    "top_k": top_k,
                    "min_score": min_score,
                },
            )

        if not ok:
            st.error(data)
            history.pop()
        else:
            assistant_msg = {
                "role": "assistant",
                "content": data["answer"],
                "abstained": data.get("abstained", False),
                "top_score": data.get("top_score"),
                "min_score": data.get("min_score", min_score),
                "model_used": data.get("model_used"),
                "citations": data.get("citations", []),
                "sources": data.get("sources", []),
            }
            st.markdown(assistant_msg["content"])
            render_assistant_details(assistant_msg)
            history.append(assistant_msg)