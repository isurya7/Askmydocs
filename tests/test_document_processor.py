from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.core.errors import (
    EmptyDocument,
    FileTooLarge,
    InvalidDocument,
    UnsupportedFileType,
)
from app.services.document_processor import (
    chunk_pages,
    extract_pages,
    get_extension,
    save_upload,
)


def test_extension():
    assert get_extension("Notes.PDF") == ".pdf"
    with pytest.raises(UnsupportedFileType):
        get_extension("virus.exe")


def test_too_large():
    with pytest.raises(FileTooLarge):
        save_upload(BytesIO(b"x" * 20), ".txt", max_bytes=10)


def test_same_content_same_hash():
    path1, hash1 = save_upload(BytesIO(b"hello"), ".txt", 100)
    path2, hash2 = save_upload(BytesIO(b"hello"), ".txt", 100)
    assert hash1 == hash2
    path1.unlink()
    path2.unlink()


def test_empty_txt(tmp_path):
    file = tmp_path / "a.txt"
    file.write_text("   \n")
    with pytest.raises(EmptyDocument):
        extract_pages(file, ".txt")


def test_blank_pdf(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    file = tmp_path / "blank.pdf"
    writer.write(file)
    with pytest.raises(EmptyDocument):
        extract_pages(file, ".pdf")


def test_fake_pdf(tmp_path):
    file = tmp_path / "fake.pdf"
    file.write_bytes(b"not a pdf")
    with pytest.raises(InvalidDocument):
        extract_pages(file, ".pdf")


def test_chunk_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_pages([(None, text)], chunk_size=100, chunk_overlap=30)
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[1].text.split()[0] in chunks[0].text.split()


def test_page_numbers_and_indexes():
    chunks = chunk_pages([(1, "first page"), (2, "second page")], 100, 10)
    assert [(c.index, c.page) for c in chunks] == [(0, 1), (1, 2)]