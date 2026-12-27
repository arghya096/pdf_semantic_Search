"""Read PDFs, split them into page-aware, content-defined chunks, and diff versions."""

import difflib
import hashlib
import re
import zlib
from pathlib import Path

from pypdf import PdfReader

SAFE_PDF_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()-]{0,150}\.pdf", re.IGNORECASE)
# About 1 in N lines is a cut point, so chunks average a few hundred characters above the minimum.
BOUNDARY_DIVISOR = 8
MAX_DIFF_CHANGES = 500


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


def page_lines(pages):
    """[(page_number, line)] for every non-empty line; used for version diffs."""
    return [(n, line.strip()) for n, text in pages for line in text.split("\n") if line.strip()]


def content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_boundary(line):
    return zlib.crc32(line.encode("utf-8")) % BOUNDARY_DIVISOR == 0


def chunk_pages(pages, chunk_chars=1200, overlap_chars=200):
    """Split text into chunks whose cut points depend on the text itself, not its position.

    A chunk ends after a line whose hash marks it as a boundary (once a minimum size is reached),
    or when the size limit is hit. An edit therefore changes only the chunk that contains it and
    the next one (through the overlap); every other chunk of a new version is byte-identical and
    can be reused without re-embedding.
    """
    min_core = chunk_chars // 3
    max_line = max(1, chunk_chars - overlap_chars)
    chunks, overlap, core = [], [], []
    overlap_size = core_size = 0

    def flush():
        nonlocal overlap, core, overlap_size, core_size
        lines = overlap + core
        content = "\n".join(text for _, text in lines)
        chunks.append(
            {
                "chunk_index": len(chunks),
                "page_start": lines[0][0],
                "page_end": lines[-1][0],
                "content": content,
                "content_hash": content_hash(content),
            }
        )
        tail, kept = [], 0
        for item in reversed(core):
            cost = len(item[1]) + 1
            if kept + cost > overlap_chars:
                break
            tail.insert(0, item)
            kept += cost
        overlap, overlap_size, core, core_size = tail, kept, [], 0

    for page, line in _lines(pages, max_line):
        cost = len(line) + 1
        if core and overlap_size + core_size + cost > chunk_chars:
            flush()
        core.append((page, line))
        core_size += cost
        if core_size >= min_core and _is_boundary(line):
            flush()

    if core:
        flush()
    return chunks


def _page_range(lines):
    return [lines[0][0], lines[-1][0]] if lines else None


def diff_pages(old_pages, new_pages, max_changes=MAX_DIFF_CHANGES):
    """Line-level diff of two versions: (changes, stats). Each change keeps its page numbers."""
    old, new = page_lines(old_pages), page_lines(new_pages)
    matcher = difflib.SequenceMatcher(None, [t for _, t in old], [t for _, t in new], autojunk=False)
    opcodes = matcher.get_opcodes()
    changes, added, removed = [], 0, 0
    kinds = {"replace": "modified", "delete": "removed", "insert": "added"}
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        removed += i2 - i1
        added += j2 - j1
        if len(changes) < max_changes:
            changes.append(
                {
                    "type": kinds[tag],
                    "old_pages": _page_range(old[i1:i2]),
                    "new_pages": _page_range(new[j1:j2]),
                    "old": "\n".join(t for _, t in old[i1:i2]),
                    "new": "\n".join(t for _, t in new[j1:j2]),
                }
            )
    stats = {
        "lines_added": added,
        "lines_removed": removed,
        "change_blocks": sum(1 for op in opcodes if op[0] != "equal"),
        "similarity_ratio": round(matcher.ratio(), 4),
    }
    return changes, stats
