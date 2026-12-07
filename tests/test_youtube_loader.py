from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.ingestion import youtube_loader


VIDEO_ID = "wtDDjBOfTZo"
VIDEO_URL = f"https://youtu.be/{VIDEO_ID}"


class MockTranscript(list):

    language_code = "en"
    is_generated = True


@pytest.fixture
def mock_transcript(monkeypatch):

    transcript = MockTranscript([
        SimpleNamespace(
            text="Machine learning learns from data.",
            start=0.0,
            duration=5.0
        ),
        SimpleNamespace(
            text="Models generalize to unseen data.",
            start=3.0,
            duration=5.0
        )
    ])

    monkeypatch.setattr(
        youtube_loader,
        "fetch_youtube_transcript",
        Mock(return_value=transcript)
    )

    return transcript


def test_successful_extraction(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert len(documents) == 2

    assert documents[0]["text"] == (
        "Machine learning learns from data."
    )


def test_metadata_preservation(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    metadata = documents[0]["metadata"]

    assert metadata["source_type"] == "youtube"
    assert metadata["video_id"] == VIDEO_ID
    assert metadata["language"] == "en"
    assert metadata["is_generated"] is True

    assert metadata["source_url"] == (
        f"https://www.youtube.com/watch?v={VIDEO_ID}"
    )


def test_timestamp_calculation(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert documents[0]["metadata"]["start_time"] == 0.0
    assert documents[0]["metadata"]["end_time"] == 5.0

    assert documents[1]["metadata"]["start_time"] == 3.0
    assert documents[1]["metadata"]["end_time"] == 8.0


def test_overlapping_timestamps(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert (
        documents[1]["metadata"]["start_time"]
        < documents[0]["metadata"]["end_time"]
    )


def test_transcript_duration(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert all(
        doc["metadata"]["duration"] == 8.0
        for doc in documents
    )


def test_segment_numbering(mock_transcript):

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert [
        doc["metadata"]["segment_index"]
        for doc in documents
    ] == [1, 2]


def test_chronological_order(mock_transcript):

    mock_transcript.reverse()

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert documents[0]["metadata"]["start_time"] == 0.0
    assert documents[1]["metadata"]["start_time"] == 3.0


def test_blank_caption_skipped(mock_transcript):

    mock_transcript.append(
        SimpleNamespace(
            text="   ",
            start=8.0,
            duration=2.0
        )
    )

    documents = youtube_loader.load_youtube(VIDEO_URL)

    assert len(documents) == 2


def test_empty_transcript(mock_transcript):

    mock_transcript.clear()

    with pytest.raises(
        ValueError,
        match="No readable YouTube transcript"
    ):

        youtube_loader.load_youtube(VIDEO_URL)


@pytest.mark.parametrize(
    "start,duration",
    [
        (-1.0, 5.0),
        (0.0, -2.0),
        (0.0, 0.0),
        (float("nan"), 5.0),
        (0.0, float("inf"))
    ]
)
def test_invalid_timestamps(
    mock_transcript,
    start,
    duration
):

    mock_transcript[0].start = start
    mock_transcript[0].duration = duration

    with pytest.raises(ValueError):

        youtube_loader.load_youtube(VIDEO_URL)


def test_duration_limit(mock_transcript):

    mock_transcript[1].start = 1800.0

    with pytest.raises(
        ValueError,
        match="30-minute limit"
    ):

        youtube_loader.load_youtube(VIDEO_URL)


def test_invalid_url(monkeypatch):

    mock_fetch = Mock()

    monkeypatch.setattr(
        youtube_loader,
        "fetch_youtube_transcript",
        mock_fetch
    )

    with pytest.raises(ValueError):

        youtube_loader.load_youtube(
            "https://google.com"
        )

    mock_fetch.assert_not_called()

@pytest.fixture
def mock_api(monkeypatch):

    api = Mock()

    monkeypatch.setattr(
        youtube_loader,
        "YouTubeTranscriptApi",
        Mock(return_value=api)
    )

    return api


def test_manual_caption_priority(mock_api):

    transcript_list = mock_api.list.return_value

    manual = (
        transcript_list
        .find_manually_created_transcript
        .return_value
    )

    result = youtube_loader.fetch_youtube_transcript(
        VIDEO_ID
    )

    assert result == manual.fetch.return_value

    transcript_list.find_manually_created_transcript \
        .assert_called_once_with(
            youtube_loader.PREFERRED_LANGUAGES
        )

    transcript_list.find_generated_transcript \
        .assert_not_called()


def test_generated_caption_fallback(mock_api):

    transcript_list = mock_api.list.return_value

    transcript_list.find_manually_created_transcript \
        .side_effect = youtube_loader.NoTranscriptFound(
            VIDEO_ID,
            youtube_loader.PREFERRED_LANGUAGES,
            transcript_list
        )

    generated = (
        transcript_list
        .find_generated_transcript
        .return_value
    )

    result = youtube_loader.fetch_youtube_transcript(
        VIDEO_ID
    )

    assert result == generated.fetch.return_value

    transcript_list.find_generated_transcript \
        .assert_called_once_with(
            youtube_loader.PREFERRED_LANGUAGES
        )


@pytest.mark.parametrize(
    "exception_class,expected_message",
    [
        (
            youtube_loader.TranscriptsDisabled,
            "Captions are disabled"
        ),
        (
            youtube_loader.VideoUnavailable,
            "video is unavailable"
        ),
        (
            youtube_loader.RequestBlocked,
            "restricted transcript requests"
        ),
        (
            youtube_loader.IpBlocked,
            "restricted transcript requests"
        )
    ]
)
def test_youtube_retrieval_errors(
    mock_api,
    exception_class,
    expected_message
):

    mock_api.list.side_effect = exception_class(
        VIDEO_ID
    )

    with pytest.raises(
        youtube_loader.YouTubeIngestionError,
        match=expected_message
    ):

        youtube_loader.fetch_youtube_transcript(
            VIDEO_ID
        )


def test_no_english_captions(mock_api):

    transcript_list = mock_api.list.return_value

    error = youtube_loader.NoTranscriptFound(
        VIDEO_ID,
        youtube_loader.PREFERRED_LANGUAGES,
        transcript_list
    )

    transcript_list.find_manually_created_transcript \
        .side_effect = error

    transcript_list.find_generated_transcript \
        .side_effect = error

    with pytest.raises(
        youtube_loader.YouTubeIngestionError,
        match="No supported English captions"
    ):

        youtube_loader.fetch_youtube_transcript(
            VIDEO_ID
        )