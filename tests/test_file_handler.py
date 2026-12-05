import pytest

from app.utils.file_handler import (
    save_chunks,
    load_chunks
)


def test_save_and_load_chunks(tmp_path):

    chunks = [
        {
            "text": "Machine Learning",
            "metadata": {
                "source": "sample.pdf",
                "page_number": 1
            }
        }
    ]

    output_path = tmp_path / "chunks.json"

    save_chunks(chunks, str(output_path))

    assert output_path.exists()

    loaded_chunks = load_chunks(str(output_path))

    assert loaded_chunks == chunks


def test_unicode_preservation(tmp_path):

    chunks = [
        {
            "text": "Accuracy = 95% · α + β → γ",
            "metadata": {
                "page_number": 1
            }
        }
    ]

    output_path = tmp_path / "unicode.json"

    save_chunks(chunks, str(output_path))

    loaded_chunks = load_chunks(str(output_path))

    assert loaded_chunks == chunks


def test_missing_json_file(tmp_path):

    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):

        load_chunks(str(missing_path))