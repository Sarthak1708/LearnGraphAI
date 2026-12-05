import pytest

from uuid import UUID

from app.preprocessing.chunker import create_chunks


def sample_pages():

    return [
        {
            "text": "Machine learning is a subset of AI. " * 100,
            "metadata": {
                "source": "sample.pdf",
                "source_type": "pdf",
                "page_number": 1
            }
        }
    ]


def test_chunk_generation():

    chunks = create_chunks(sample_pages())

    assert len(chunks) > 1


def test_maximum_chunk_size():

    chunks = create_chunks(
        sample_pages(),
        chunk_size=500,
        chunk_overlap=75
    )

    assert all(
        len(chunk["text"]) <= 500
        for chunk in chunks
    )


def test_chunk_metadata():

    chunks = create_chunks(sample_pages())

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert metadata["source"] == "sample.pdf"
        assert metadata["page_number"] == 1
        assert "chunk_id" in metadata
        assert "chunk_index" in metadata

        assert metadata["character_count"] == len(
            chunk["text"]
        )


def test_unique_chunk_ids():

    chunks = create_chunks(sample_pages())

    ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))

    # Check whether each ID is a valid UUID
    for chunk_id in ids:
        UUID(chunk_id)


def test_invalid_chunk_overlap():

    with pytest.raises(ValueError):

        create_chunks(
            sample_pages(),
            chunk_size=500,
            chunk_overlap=600
        )


def test_invalid_chunk_size():

    with pytest.raises(ValueError):

        create_chunks(
            sample_pages(),
            chunk_size=0,
            chunk_overlap=0
        )


def test_empty_input():

    assert create_chunks([]) == []