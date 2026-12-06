import pytest

from app.rag.context_builder import build_context


@pytest.fixture
def sample_results():

    return [
        {
            "text": "PCA reduces dimensionality.",
            "metadata": {
                "source": "ml_notes.pdf",
                "page_number": 14,
                "chunk_id": "chunk-1"
            },
            "similarity_score": 0.85
        },
        {
            "text": "PCA uses principal components.",
            "metadata": {
                "source": "ml_notes.pdf",
                "page_number": 15,
                "chunk_id": "chunk-2"
            },
            "similarity_score": 0.80
        }
    ]


def test_context_contains_text(sample_results):

    context, sources = build_context(sample_results)

    assert "PCA reduces dimensionality." in context

    assert "PCA uses principal components." in context


def test_source_identifiers(sample_results):

    context, sources = build_context(sample_results)

    assert "[S1]" in context
    assert "[S2]" in context

    assert sources[0]["source_id"] == "S1"
    assert sources[1]["source_id"] == "S2"


def test_metadata_preserved(sample_results):

    context, sources = build_context(sample_results)

    assert sources[0]["source"] == "ml_notes.pdf"

    assert sources[0]["page_number"] == 14

    assert sources[0]["chunk_id"] == "chunk-1"

    assert sources[0]["similarity_score"] == 0.85


def test_empty_context():

    context, sources = build_context([])

    assert context == ""

    assert sources == []