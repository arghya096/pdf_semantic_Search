import pytest

from app.pdf_loader import chunk_pages, document_title, safe_pdf_name


def test_chunks_respect_size_and_track_pages():
    pages = [(1, "\n".join(f"page one line {i} " + "x" * 50 for i in range(30))),
             (2, "\n".join(f"page two line {i} " + "y" * 50 for i in range(30)))]
    chunks = chunk_pages(pages, chunk_chars=500, overlap_chars=100)

    assert len(chunks) > 2
    assert all(len(c["content"]) <= 500 for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[0]["page_start"] == 1
    assert chunks[-1]["page_end"] == 2
    assert any(c["page_start"] == 1 and c["page_end"] == 2 for c in chunks)


def test_chunks_overlap_previous_context():
    pages = [(1, "\n".join(f"line {i:03d} " + "z" * 40 for i in range(40)))]
    chunks = chunk_pages(pages, chunk_chars=300, overlap_chars=120)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt["content"].split("\n")[0] in prev["content"]


def test_long_line_is_split():
    chunks = chunk_pages([(1, "word " * 1000)], chunk_chars=300, overlap_chars=0)
    assert all(len(c["content"]) <= 300 for c in chunks)
    assert "".join(c["content"] for c in chunks).count("word") == 1000


def test_document_title():
    from pathlib import Path

    assert document_title(Path("01_leading_edge_erosion_repair.pdf")) == "Leading Edge Erosion Repair"


@pytest.mark.parametrize("name", ["../../etc/passwd.pdf", "C:\\temp\\manual.pdf", "manual.pdf"])
def test_safe_pdf_name_strips_directories(name):
    assert "/" not in safe_pdf_name(name) and "\\" not in safe_pdf_name(name)


@pytest.mark.parametrize("name", ["", "manual.exe", ".hidden.pdf", "a<b>.pdf", "../"])
def test_safe_pdf_name_rejects_bad_names(name):
    with pytest.raises(ValueError):
        safe_pdf_name(name)
