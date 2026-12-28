from pathlib import Path
import re

from pypdf import PdfReader


def normalize_subject(subject: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", subject.strip().lower()).strip("-")
    if not slug:
        raise ValueError("Subject name must contain letters or numbers.")
    return slug[:50]


def sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem).strip("._-")
    if not stem:
        stem = "document"
    return f"{stem[:80]}.pdf"


def clean_text(raw: str) -> str:
    text = raw.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: Path) -> tuple[list[dict], int, int]:
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")

    total_pages = len(reader.pages)
    pages = []
    empty_pages = 0

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            empty_pages += 1
            continue
        pages.append({"page_number": page_num, "text": cleaned})

    return pages, total_pages, empty_pages


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            window = text[start:end]
            best_break = -1
            for separator in ("\n\n", "\n", ". ", " "):
                pos = window.rfind(separator)
                if pos > chunk_size // 2:
                    best_break = pos + len(separator)
                    break
            if best_break != -1:
                end = start + best_break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        if next_start < text_length and text[next_start - 1] not in (" ", "\n"):
            space_pos = text.find(" ", next_start, end)
            if space_pos != -1:
                next_start = space_pos + 1
        start = next_start

    return chunks


def process_pdf(
    pdf_path: Path,
    doc_id: str,
    subject: str,
    source_filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict:
    pages, total_pages, empty_pages = extract_pages(pdf_path)

    chunks = []
    global_idx = 0

    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, chunk_overlap)
        for page_chunk_idx, text in enumerate(page_chunks):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}-p{page['page_number']}-c{page_chunk_idx}",
                    "doc_id": doc_id,
                    "subject": subject,
                    "filename": source_filename,
                    "page_number": page["page_number"],
                    "chunk_index": global_idx,
                    "char_count": len(text),
                    "text": text,
                }
            )
            global_idx += 1

    return {
        "doc_id": doc_id,
        "subject": subject,
        "filename": source_filename,
        "total_pages": total_pages,
        "processed_pages": len(pages),
        "empty_pages": empty_pages,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "total_chunks": len(chunks),
        "chunks": chunks,
    }