import pytest

from copy import deepcopy

from app.rag.context_builder import build_context


@pytest.fixture
def retrieved_chunks():

    return [
        {
            "text": "PCA reduces dimensionality.",
            "metadata": {
                "source": "notes.pdf",
                "source_type": "pdf",
                "page_number": 14,
                "chunk_id": "chunk-1",
                "document_id": "doc-1"
            },
            "similarity_score": 0.85
        },
        {
            "text": "Supervised learning uses labels.",
            "metadata": {
                "source": "lecture.pptx",
                "source_type": "pptx",
                "slide_number": 5,
                "chunk_id": "chunk-2",
                "document_id": "doc-2"
            },
            "similarity_score": 0.82
        },
        {
            "text": "Gradient descent minimizes loss.",
            "metadata": {
                "source": "lecture.mp3",
                "source_type": "audio",
                "start_time": 0,
                "end_time": 54,
                "chunk_id": "chunk-3",
                "document_id": "doc-3"
            },
            "similarity_score": 0.80
        },
        {
            "text": "Overfitting reduces generalization.",
            "metadata": {
                "source": "lecture.mp4",
                "source_type": "video",
                "start_time": 60,
                "end_time": 120,
                "chunk_id": "chunk-4",
                "document_id": "doc-4"
            },
            "similarity_score": 0.78
        },
        {
            "text": "Example educational captions.",
            "metadata": {
                "source": "YouTube: wtDDjBOfTZo",
                "source_type": "youtube",
                "start_time": 51,
                "end_time": 100,
                "source_url": (
                    "https://www.youtube.com/watch"
                    "?v=wtDDjBOfTZo"
                ),
                "chunk_id": "chunk-5",
                "document_id": "doc-5"
            },
            "similarity_score": 0.75
        }
    ]


def test_multisource_context(retrieved_chunks):

    context, sources = build_context(retrieved_chunks)

    assert len(sources) == 5

    for chunk in retrieved_chunks:

        assert chunk["text"] in context


def test_source_identifiers(retrieved_chunks):

    _, sources = build_context(retrieved_chunks)

    assert [
        source["source_id"]
        for source in sources
    ] == ["S1", "S2", "S3", "S4", "S5"]


@pytest.mark.parametrize(
    "index, expected",
    [
        (0, "Page 14"),
        (1, "Slide 5"),
        (2, "00:00 - 00:54"),
        (3, "01:00 - 02:00"),
        (4, "00:51 - 01:40")
    ]
)
def test_source_locations(
    retrieved_chunks,
    index,
    expected
):

    context, sources = build_context(
        retrieved_chunks
    )

    assert sources[index]["location"] == expected

    assert f"Location: {expected}" in context


def test_youtube_context_link(retrieved_chunks):

    context, sources = build_context(
        retrieved_chunks
    )

    expected = (
        "https://www.youtube.com/watch"
        "?v=wtDDjBOfTZo&t=51s"
    )

    assert sources[4]["source_url"] == expected

    assert expected in context


def test_original_metadata_unchanged(
    retrieved_chunks
):

    original = deepcopy(retrieved_chunks)

    build_context(retrieved_chunks)

    assert retrieved_chunks == original