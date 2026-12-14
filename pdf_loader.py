"""Read PDFs and split them into page-aware, overlapping text chunks."""

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

SAFE_PDF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()-]{0,150}\.pdf", re.IGNORECASE)


def safe_pdf_name(filename):
    """Return the bare file name if it is a safe PDF name, else raise ValueError."""
    name = Path((filename or "").replace("\\", "/")).name
    if not SAFE_PDF_NAME.fullmatch(name):
        raise ValueError(
            "File name must end in .pdf and contain only letters, digits, spaces, '.', '_', '-', '(' or ')'"
        )
    return name


def find_pdfs(pdf_dir: Path):
    return sorted(p for p in pdf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pages(path: Path):
    """Return [(page_number, text)] for pages that contain extractable text."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            pages.append((number, text))
    return pages


def document_title(path: Path):
    name = re.sub(r"^\d+[_\-\s]*", "", path.stem)
    return re.sub(r"[_\-]+", " ", name).strip().title() or path.stem


def _lines(pages, max_chars):
    for number, text in pages:
        for line in text.split("\n"):
            line = line.strip()
            while len(line) > max_chars:
                cut = line.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                yield number, line[:cut]
                line = line[cut:].strip()
            if line:
                yield number, line


def chunk_pages(pages, chunk_chars=1200, overlap_chars=200):
    """Pack lines into chunks of at most chunk_chars, repeating up to overlap_chars of context."""
    chunks, current, size = [], [], 0

    def flush():
        chunks.append(
            {
                "chunk_index": len(chunks),
                "page_start": current[0][0],
                "page_end": current[-1][0],
                "content": "\n".join(text for _, text in current),
            }
        )

    for page, line in _lines(pages, chunk_chars):
        cost = len(line) + 1
        if current and size + cost > chunk_chars:
            flush()
            overlap, kept = [], 0
            for prev in reversed(current):
                prev_cost = len(prev[1]) + 1
                if kept + prev_cost > overlap_chars or kept + prev_cost + cost > chunk_chars:
                    break
                overlap.insert(0, prev)
                kept += prev_cost
            current, size = overlap, kept
        current.append((page, line))
        size += cost

    if current:
        flush()
    return chunks
