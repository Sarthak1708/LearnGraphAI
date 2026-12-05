import pytest
import pymupdf

from app.ingestion.pdf_loader import load_pdf


def test_pdf_extraction(tmp_path):

    pdf_path = tmp_path / "test.pdf"

    # Create a temporary PDF
    with pymupdf.open() as document:

        page = document.new_page()

        page.insert_text(
            (72, 72),
            "Machine learning is a subset of AI."
        )

        document.save(pdf_path)

    # Extract the PDF
    pages = load_pdf(str(pdf_path))

    assert len(pages) == 1
    assert "Machine learning" in pages[0]["text"]


def test_pdf_metadata(tmp_path):

    pdf_path = tmp_path / "metadata.pdf"

    with pymupdf.open() as document:

        page = document.new_page()
        page.insert_text((72, 72), "Artificial Intelligence")

        document.save(pdf_path)

    pages = load_pdf(str(pdf_path))

    metadata = pages[0]["metadata"]

    assert metadata["source"] == "metadata.pdf"
    assert metadata["source_type"] == "pdf"
    assert metadata["page_number"] == 1


def test_missing_pdf(tmp_path):

    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):

        load_pdf(str(missing_path))


def test_invalid_file_type(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text("Sample text")

    with pytest.raises(ValueError):

        load_pdf(str(file_path))