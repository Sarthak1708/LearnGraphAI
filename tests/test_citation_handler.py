import pytest

from app.rag.citation_handler import validate_citations


@pytest.fixture
def sources():

    return [
        {
            "source_id": "S1",
            "source": "ml_notes.pdf",
            "page_number": 14
        },
        {
            "source_id": "S2",
            "source": "ml_notes.pdf",
            "page_number": 15
        }
    ]


def test_valid_citation(sources):

    result = validate_citations(
        "PCA reduces dimensions [S1].",
        sources
    )

    assert result["is_valid"] is True

    assert result["cited_ids"] == ["S1"]


def test_multiple_citations(sources):

    result = validate_citations(
        "PCA reduces dimensions [S1][S2].",
        sources
    )

    assert result["is_valid"] is True

    assert len(result["cited_sources"]) == 2


def test_invalid_citation(sources):

    result = validate_citations(
        "PCA reduces dimensions [S9].",
        sources
    )

    assert result["is_valid"] is False

    assert result["invalid_ids"] == ["S9"]


def test_missing_citations(sources):

    result = validate_citations(
        "PCA reduces dimensions.",
        sources
    )

    assert result["is_valid"] is False


def test_duplicate_citations(sources):

    result = validate_citations(
        "PCA reduces dimensions [S1]. "
        "It preserves variance [S1].",
        sources
    )

    assert result["is_valid"] is True

    assert result["cited_ids"] == ["S1"]


def test_grouped_citation_format(sources):

    result = validate_citations(
        "PCA reduces dimensions [S1, S2].",
        sources
    )

    assert result["is_valid"] is False