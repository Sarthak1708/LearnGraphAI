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


def test_keyword_only_chunk():

    from app.rag.context_builder import build_context

    chunks = [{
        "text": "Gradient descent minimizes loss.",
        "metadata": {
            "source": "lecture.pdf",
            "source_type": "pdf",
            "page_number": 5,
            "chunk_id": "chunk-1"
        },
        "similarity_score": None,
        "keyword_score": 0.3,
        "rrf_score": 0.016
    }]

    context, sources = build_context(chunks)

    assert "[S1]" in context
    assert sources[0]["similarity_score"] is None
    assert sources[0]["keyword_score"] == 0.3


def test_reranking_scores_preserved():

    from app.rag.context_builder import build_context

    chunks = [{
        "text": "Gradient descent minimizes loss.",
        "metadata": {
            "source": "lecture.pdf",
            "source_type": "pdf",
            "page_number": 5
        },
        "similarity_score": 0.8,
        "keyword_score": 0.3,
        "rrf_score": 0.032,
        "reranker_score": 8.5,
        "original_rank": 3,
        "reranked_rank": 1
    }]

    context, sources = build_context(chunks)

    assert sources[0]["reranker_score"] == 8.5
    assert sources[0]["original_rank"] == 3
    assert sources[0]["reranked_rank"] == 1


def test_scores_not_in_llm_context():

    from app.rag.context_builder import build_context

    chunks = [{
        "text": "PCA reduces dimensionality.",
        "metadata": {
            "source": "lecture.pdf",
            "source_type": "pdf",
            "page_number": 10
        },
        "reranker_score": 9.123456
    }]

    context, sources = build_context(chunks)

    assert "9.123456" not in context
    assert sources[0]["reranker_score"] == 9.123456
