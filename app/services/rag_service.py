import re

import httpx

from app.config import get_llm_config
from app.services.vector_store import search_subject_index

ABSTENTION_MESSAGE = (
    "I couldn't find enough relevant information in the uploaded notes "
    "for this subject to answer that reliably."
)


def _build_prompts(subject: str, question: str, chunks: list[dict]) -> tuple[str, str]:
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        context_blocks.append(
            f"[S{idx}] File: {chunk['filename']} | Page: {chunk['page_number']}\n"
            f"{chunk['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a strict teaching assistant answering questions solely from the "
        "provided lecture-note excerpts.\n"
        "Rules:\n"
        "1. Use only facts directly supported by the excerpts below; do not bring in outside knowledge.\n"
        "2. Cite supporting excerpts inline using square-bracket tags like [S1] or [S2].\n"
        "3. Keep answers clear, concise, and faithful to the terminology in the notes.\n"
        f"4. If the excerpts do not contain enough information to answer the question, reply with exactly: \"{ABSTENTION_MESSAGE}\""
    )

    user_prompt = (
        f"Subject: {subject}\n"
        f"Question: {question}\n\n"
        f"Excerpts:\n{context_text}"
    )
    return system_prompt, user_prompt


def _extract_cited_indices(answer: str, max_index: int) -> list[int]:
    matches = re.findall(r"\[S(\d+)\]", answer)
    valid = {int(m) for m in matches if 1 <= int(m) <= max_index}
    return sorted(valid)


def _call_llm(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    cfg = get_llm_config()
    provider = cfg["provider"]
    api_key = cfg["api_key"]
    model = cfg["model"]
    base_url = cfg["base_url"]

    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "LLM_API_KEY is missing or still set to the placeholder value in .env."
        )
    if not model or model == "your_active_model_name":
        raise RuntimeError(
            "LLM_MODEL is missing or still set to the placeholder value in .env."
        )
    
    timeout = httpx.Timeout(connect=15.0, read=90.0, write=15.0, pool=15.0)
    with httpx.Client(timeout=timeout) as client:
        if provider == "gemini":
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/"
                f"models/{model}:generateContent"
            )
            response = client.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.1},
                },
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError("LLM returned no candidate response.")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise RuntimeError("LLM returned an empty response.")
            return text, model

        if provider in ("openai", "groq", "openai_compatible"):
            resolved_base = base_url or (
                "https://api.groq.com/openai/v1"
                if provider == "groq"
                else "https://api.openai.com/v1"
            )
            url = f"{resolved_base}/chat/completions"
            response = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("LLM returned no choices.")
            text = (choices[0].get("message", {}).get("content") or "").strip()
            if not text:
                raise RuntimeError("LLM returned an empty response.")
            return text, model

    raise RuntimeError(f"Unsupported LLM_PROVIDER '{provider}'.")


def answer_question(
    subject: str,
    question: str,
    top_k: int,
    min_score: float,
) -> dict:
    raw_search = search_subject_index(
        subject=subject,
        query=question,
        top_k=top_k,
        min_score=-1.0,
    )
    all_results = raw_search["results"]
    top_score = all_results[0]["score"] if all_results else None
    qualified = [item for item in all_results if item["score"] >= min_score]

    if not qualified:
        return {
            "subject": subject,
            "question": question,
            "abstained": True,
            "reason": f"No retrieved chunks met the similarity threshold ({min_score}).",
            "answer": ABSTENTION_MESSAGE,
            "model_used": None,
            "top_score": top_score,
            "min_score": min_score,
            "citations_grounded": True,
            "citations": [],
            "sources": [],
        }

    system_prompt, user_prompt = _build_prompts(subject, question, qualified)
    answer_text, model_used = _call_llm(system_prompt, user_prompt)

    sources = []
    for idx, item in enumerate(qualified, start=1):
        sources.append(
            {
                "tag": f"S{idx}",
                "score": item["score"],
                "chunk_id": item["chunk_id"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "text": item["text"],
            }
        )

    model_abstained = ABSTENTION_MESSAGE.lower()[:32] in answer_text.lower()
    cited_indices = _extract_cited_indices(answer_text, len(sources))
    citations = (
        []
        if model_abstained
        else [
            {
                "tag": sources[i - 1]["tag"],
                "filename": sources[i - 1]["filename"],
                "page_number": sources[i - 1]["page_number"],
                "chunk_id": sources[i - 1]["chunk_id"],
                "score": sources[i - 1]["score"],
                "excerpt": sources[i - 1]["text"][:220],
            }
            for i in cited_indices
        ]
    )

    return {
        "subject": subject,
        "question": question,
        "abstained": model_abstained,
        "reason": (
            "Retrieved excerpts did not contain the answer."
            if model_abstained
            else None
        ),
        "answer": answer_text,
        "model_used": model_used,
        "top_score": top_score,
        "min_score": min_score,
        "citations_grounded": True if model_abstained else len(citations) > 0,
        "citations": citations,
        "sources": sources,
    }