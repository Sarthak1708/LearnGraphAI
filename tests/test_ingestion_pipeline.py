import pytest

from app.ingestion import ingestion_pipeline


@pytest.fixture
def sample_slides():

    return [
        {
            "text": (
                "FOUNDATIONS\n\n"
                "PCA reduces dimensionality.\n\n"
                "02 / 25"
            ),
            "metadata": {
                "source": "sample.pptx",
                "source_type": "pptx",
                "slide_number": 2
            }
        }
    ]


def test_pptx_cleaning(sample_slides):

    cleaned = ingestion_pipeline.clean_pptx_slides(
        sample_slides
    )

    text = cleaned[0]["text"]

    assert "02 / 25" not in text

    assert "FOUNDATIONS" in text

    assert "PCA reduces dimensionality." in text


def test_metadata_preservation(sample_slides):

    cleaned = ingestion_pipeline.clean_pptx_slides(
        sample_slides
    )

    assert (
        cleaned[0]["metadata"]
        == sample_slides[0]["metadata"]
    )

    assert (
        cleaned[0]["metadata"]
        is not sample_slides[0]["metadata"]
    )


def test_empty_slide_cleaning():

    slides = [
        {
            "text": " \n\n ",
            "metadata": {
                "source_type": "pptx",
                "slide_number": 1
            }
        }
    ]

    result = ingestion_pipeline.clean_pptx_slides(
        slides
    )

    assert result == []


def test_pptx_ingestion(
    sample_slides,
    monkeypatch
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        lambda path: sample_slides
    )

    chunks = ingestion_pipeline.ingest_document(
        "sample.pptx"
    )

    assert len(chunks) == 1

    metadata = chunks[0]["metadata"]

    assert metadata["source_type"] == "pptx"

    assert metadata["slide_number"] == 2

    assert "chunk_id" in metadata

    assert "02 / 25" not in chunks[0]["text"]


def test_pdf_ingestion(monkeypatch):

    pages = [
        {
            "text": (
                "Machine learning learns patterns."
            ),
            "metadata": {
                "source": "sample.pdf",
                "source_type": "pdf",
                "page_number": 1
            }
        }
    ]

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        lambda path: pages
    )

    chunks = ingestion_pipeline.ingest_document(
        "sample.pdf"
    )

    assert len(chunks) == 1

    assert chunks[0]["metadata"]["page_number"] == 1

    assert chunks[0]["metadata"]["source_type"] == "pdf"


def test_unsupported_source_type(monkeypatch):

    documents = [
        {
            "text": "Sample content",
            "metadata": {
                "source_type": "unknown"
            }
        }
    ]

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        lambda path: documents
    )

    with pytest.raises(
        ValueError,
        match="Unsupported source type"
    ):

        ingestion_pipeline.ingest_document(
            "sample.xyz"
        )


def test_empty_after_preprocessing(monkeypatch):

    slides = [
        {
            "text": "02 / 25",
            "metadata": {
                "source_type": "pptx",
                "slide_number": 2
            }
        }
    ]

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        lambda path: slides
    )

    with pytest.raises(
        ValueError,
        match="No content remaining"
    ):

        ingestion_pipeline.ingest_document(
            "sample.pptx"
        )
from unittest.mock import Mock

from app.ingestion import ingestion_pipeline


def make_audio_segment(index, text, start, end):

    return {
        "text": text,
        "metadata": {
            "source": "lecture.mp3",
            "source_type": "audio",
            "segment_index": index,
            "start_time": start,
            "end_time": end,
            "language": "en",
            "duration": 120.0
        }
    }


@pytest.fixture
def audio_segments():

    return [
        make_audio_segment(
            1,
            "Gradient descent minimizes loss.",
            0,
            10
        ),
        make_audio_segment(
            2,
            "Learning rate controls step size.",
            10,
            20
        ),
        make_audio_segment(
            3,
            "SGD updates model parameters.",
            20,
            30
        )
    ]


def test_audio_ingestion(
    monkeypatch,
    audio_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=audio_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp3"
    )

    assert len(chunks) == 1

    assert "Gradient descent" in chunks[0]["text"]
    assert "Learning rate" in chunks[0]["text"]
    assert "SGD" in chunks[0]["text"]


def test_audio_chunk_metadata(
    monkeypatch,
    audio_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=audio_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp3"
    )

    metadata = chunks[0]["metadata"]

    assert metadata["source"] == "lecture.mp3"
    assert metadata["source_type"] == "audio"
    assert metadata["start_time"] == 0
    assert metadata["end_time"] == 30
    assert metadata["language"] == "en"
    assert metadata["segment_count"] == 3

    assert "chunk_id" in metadata
    assert "chunk_index" in metadata
    assert "character_count" in metadata


def test_audio_chunk_size(
    monkeypatch,
    audio_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=audio_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp3",
        chunk_size=50,
        chunk_overlap=10
    )

    assert len(chunks) > 1

    assert all(
        len(chunk["text"]) <= 50
        for chunk in chunks
    )


def test_audio_unique_chunk_ids(
    monkeypatch,
    audio_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=audio_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp3",
        chunk_size=50,
        chunk_overlap=10
    )

    chunk_ids = {
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    }

    assert len(chunk_ids) == len(chunks)


def test_audio_timestamp_validity(
    monkeypatch,
    audio_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=audio_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp3"
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert (
            0 <= metadata["start_time"]
            <= metadata["end_time"]
            <= metadata["duration"]
        )


def test_audio_pipeline_prompt(
    monkeypatch,
    audio_segments
):

    mock_loader = Mock(
        return_value=audio_segments
    )

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        mock_loader
    )

    prompt = "A lecture about gradient descent."

    ingestion_pipeline.ingest_document(
        "lecture.mp3",
        initial_prompt=prompt
    )

    mock_loader.assert_called_once_with(
        "lecture.mp3",
        initial_prompt=prompt
    )


def test_empty_audio_after_grouping(
    monkeypatch
):

    segments = [
        make_audio_segment(
            1,
            "   ",
            0,
            10
        )
    ]

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=segments)
    )

    with pytest.raises(ValueError):

        ingestion_pipeline.ingest_document(
            "lecture.mp3"
        )

from unittest.mock import Mock


@pytest.fixture
def sample_video_segments():

    texts = [
        "Overfitting occurs when a model memorizes training data.",
        "Underfitting occurs when a model is too simple.",
        "Regularization helps improve model generalization."
    ]

    segments = []

    for index, text in enumerate(texts):

        segments.append(
            {
                "text": text,
                "metadata": {
                    "source": (
                        "overfitting_vs_underfitting_sample.mp4"
                    ),
                    "source_type": "video",
                    "segment_index": index + 1,
                    "start_time": float(index * 10),
                    "end_time": float((index + 1) * 10),
                    "language": "en",
                    "duration": 30.0
                }
            }
        )

    return segments


def test_video_ingestion(
    monkeypatch,
    sample_video_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_video_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp4"
    )

    assert len(chunks) > 0

    assert all(
        chunk["text"].strip()
        for chunk in chunks
    )


def test_video_metadata_preservation(
    monkeypatch,
    sample_video_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_video_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp4"
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert metadata["source_type"] == "video"

        assert metadata["source"] == (
            "overfitting_vs_underfitting_sample.mp4"
        )

        assert metadata["language"] == "en"

        assert metadata["duration"] == 30.0


def test_video_chunk_size(
    monkeypatch,
    sample_video_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_video_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp4",
        chunk_size=50,
        chunk_overlap=10
    )

    assert len(chunks) > 0

    assert all(
        len(chunk["text"]) <= 50
        for chunk in chunks
    )


def test_video_unique_chunk_ids(
    monkeypatch,
    sample_video_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_video_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp4",
        chunk_size=50,
        chunk_overlap=10
    )

    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_video_timestamp_preservation(
    monkeypatch,
    sample_video_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_video_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "lecture.mp4"
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert (
            0 <= metadata["start_time"]
            < metadata["end_time"]
            <= metadata["duration"]
        )


def test_video_ingestion_prompt(
    monkeypatch,
    sample_video_segments
):

    mock_loader = Mock(
        return_value=sample_video_segments
    )

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        mock_loader
    )

    prompt = "A lecture about model generalization."

    ingestion_pipeline.ingest_document(
        "lecture.mp4",
        initial_prompt=prompt
    )

    mock_loader.assert_called_once_with(
        "lecture.mp4",
        initial_prompt=prompt
    )


def test_empty_video_ingestion(monkeypatch):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=[])
    )

    with pytest.raises(ValueError):

        ingestion_pipeline.ingest_document(
            "lecture.mp4"
        )

@pytest.fixture
def sample_youtube_segments():

    texts = [
        "Machine learning learns patterns from data.",
        "Supervised learning uses labeled examples.",
        "Unsupervised learning discovers hidden patterns."
    ]

    return [
        {
            "text": text,
            "metadata": {
                "source": "YouTube: wtDDjBOfTZo",
                "source_type": "youtube",
                "video_id": "wtDDjBOfTZo",
                "source_url": (
                    "https://www.youtube.com/watch"
                    "?v=wtDDjBOfTZo"
                ),
                "segment_index": index + 1,
                "start_time": float(index * 5),
                "end_time": float((index + 1) * 5),
                "language": "en",
                "is_generated": True,
                "duration": 15.0
            }
        }

        for index, text in enumerate(texts)
    ]


def test_youtube_ingestion(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo"
    )

    assert len(chunks) > 0

    assert all(
        chunk["text"].strip()
        for chunk in chunks
    )


def test_youtube_metadata(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo"
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert metadata["source_type"] == "youtube"
        assert metadata["video_id"] == "wtDDjBOfTZo"
        assert metadata["language"] == "en"
        assert metadata["is_generated"] is True

        assert metadata["source_url"] == (
            "https://www.youtube.com/watch?v=wtDDjBOfTZo"
        )


def test_youtube_chunk_size(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo",
        chunk_size=50,
        chunk_overlap=10
    )

    assert len(chunks) > 0

    assert all(
        0 < len(chunk["text"]) <= 50
        for chunk in chunks
    )


def test_youtube_unique_chunk_ids(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo",
        chunk_size=50,
        chunk_overlap=10
    )

    ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))


def test_youtube_timestamps(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo"
    )

    for chunk in chunks:

        metadata = chunk["metadata"]

        assert (
            0 <= metadata["start_time"]
            < metadata["end_time"]
            <= metadata["duration"]
        )


def test_youtube_segment_coverage(
    monkeypatch,
    sample_youtube_segments
):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=sample_youtube_segments)
    )

    chunks = ingestion_pipeline.ingest_document(
        "https://youtu.be/wtDDjBOfTZo"
    )

    covered = set()

    for chunk in chunks:

        covered.update(
            chunk["metadata"]["segment_indices"]
        )

    assert covered == {1, 2, 3}


def test_empty_youtube_ingestion(monkeypatch):

    monkeypatch.setattr(
        ingestion_pipeline,
        "load_document",
        Mock(return_value=[])
    )

    with pytest.raises(ValueError):

        ingestion_pipeline.ingest_document(
            "https://youtu.be/wtDDjBOfTZo"
        )