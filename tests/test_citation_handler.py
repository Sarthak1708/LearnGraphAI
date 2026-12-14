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

    assert result["is_valid"] is True

from app.rag.citation_handler import (
    extract_citation_ids
)


def test_multisource_grouped_citations():

    sources = [
        {"source_id": "S1"},
        {"source_id": "S2"},
        {"source_id": "S3"}
    ]

    result = validate_citations(
        "Explanation [S1, S2, S3].",
        sources
    )

    assert result["is_valid"] is True

    assert result["cited_ids"] == [
        "S1", "S2", "S3"
    ]


def test_mixed_citation_formats():

    answer = "First [S1]. Second [S2, S3]."

    assert extract_citation_ids(answer) == [
        "S1", "S2", "S3"
    ]


def test_duplicate_grouped_citations():

    answer = "Explanation [S1, S2, S1][S2]."

    assert extract_citation_ids(answer) == [
        "S1", "S2"
    ]


def test_grouped_invalid_source():

    sources = [
        {"source_id": "S1"}
    ]

    result = validate_citations(
        "Explanation [S1, S99].",
        sources
    )

    assert result["is_valid"] is False

    assert result["invalid_ids"] == ["S99"]


def test_citation_whitespace():

    answer = "Explanation [ S1 , S2 ]."

    assert extract_citation_ids(answer) == [
        "S1", "S2"
    ]


def test_unclosed_citation():

    assert extract_citation_ids(
        "Explanation [S1, S2"
    ) == []


def test_citation_order_preserved():

    answer = "Explanation [S3, S1][S2]."

    assert extract_citation_ids(answer) == [
        "S3", "S1", "S2"
    ]


def test_cited_source_metadata_preserved():

    sources = [
        {
            "source_id": "S1",
            "source_type": "video",
            "location": "01:00 - 02:00",
            "document_id": "doc-1"
        }
    ]

    result = validate_citations(
        "Explanation [S1].",
        sources
    )

    assert result["is_valid"] is True

    assert result["cited_sources"] == sources

from app.rag.citation_handler import normalize_citations


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("【S1】", "[S1]"),
        ("［S1］", "[S1]"),
        ("【S1, S2】", "[S1, S2]"),
        ("［S1, S2］", "[S1, S2]"),
        ("[S1; S2]", "[S1, S2]"),
        ("【S1; S2】", "[S1, S2]"),
        ("[ S1 , S2 ]", "[S1, S2]"),
        ("[S1]", "[S1]"),
    ]
)
def test_normalize_citation_formats(raw, expected):

    assert normalize_citations(raw) == expected


def test_normalized_citation_validation(sources):

    result = validate_citations(
        "PCA reduces dimensions 【S1】.",
        sources
    )

    assert result["is_valid"] is True
    assert result["cited_ids"] == ["S1"]


def test_normalized_grouped_citations(sources):

    result = validate_citations(
        "Explanation ［S1; S2］.",
        sources
    )

    assert result["is_valid"] is True
    assert result["cited_ids"] == ["S1", "S2"]


def test_normalized_invalid_citation(sources):

    result = validate_citations(
        "Explanation 【S99】.",
        sources
    )

    assert result["is_valid"] is False
    assert result["invalid_ids"] == ["S99"]


def test_mixed_valid_and_invalid_citations(sources):

    result = validate_citations(
        "Explanation [S1] and 【S99】.",
        sources
    )

    assert result["is_valid"] is False
    assert result["invalid_ids"] == ["S99"]


def test_normalized_duplicate_citations():

    answer = "Explanation [S1]【S1】［S2］."

    assert extract_citation_ids(answer) == [
        "S1", "S2"
    ]


def test_normalization_preserves_regular_text():

    answer = "PCA uses matrices [1, 2] and 【important】."

    assert normalize_citations(answer) == answer


def test_normalization_preserves_unclosed_citation():

    answer = "Explanation 【S1"

    assert normalize_citations(answer) == answer


def test_normalization_is_idempotent():

    answer = "Explanation 【S1; S2】."

    normalized = normalize_citations(answer)

    assert normalize_citations(normalized) == normalized


def test_normalized_missing_citations(sources):

    result = validate_citations(
        "PCA reduces dimensionality.",
        sources
    )

    assert result["is_valid"] is False


def test_normalization_preserves_source_metadata(sources):

    result = validate_citations(
        "Explanation 【S1】.",
        sources
    )

    assert result["cited_sources"] == [sources[0]]