from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import numpy as np
import pytest

from app.transcription import transcription_engine as engine


@pytest.fixture
def mock_media(monkeypatch):

    # Simulate 10 seconds of decoded audio
    audio = np.zeros(
        16000 * 10,
        dtype=np.float32
    )

    mock_decoder = Mock(return_value=audio)

    monkeypatch.setattr(
        engine,
        "decode_audio",
        mock_decoder
    )

    # Simulate a valid audio stream
    mock_validator = Mock()

    monkeypatch.setattr(
        engine,
        "validate_audio_stream",
        mock_validator
    )

    # Simulate Whisper transcription
    segments = [
        SimpleNamespace(
            text="Gradient descent minimizes loss.",
            start=0.0,
            end=4.0
        ),
        SimpleNamespace(
            text="Learning rate controls step size.",
            start=4.0,
            end=9.0
        )
    ]

    info = SimpleNamespace(language="en")

    mock_model = Mock()

    mock_model.transcribe.return_value = (
        segments,
        info
    )

    monkeypatch.setattr(
        engine,
        "get_whisper_model",
        Mock(return_value=mock_model)
    )

    return mock_decoder, mock_model, mock_validator


# 1. Verify transcription output
def test_transcription_output(mock_media):

    documents = engine.transcribe_media(
        "lecture.mp3",
        source_type="audio"
    )

    assert len(documents) == 2

    assert documents[0]["text"] == (
        "Gradient descent minimizes loss."
    )


# 2-3. Verify audio and video metadata
@pytest.mark.parametrize(
    "source_type,filename",
    [
        ("audio", "lecture.mp3"),
        ("video", "lecture.mp4")
    ]
)
def test_source_metadata(
    mock_media,
    source_type,
    filename
):

    documents = engine.transcribe_media(
        filename,
        source_type=source_type
    )

    metadata = documents[0]["metadata"]

    assert metadata["source"] == filename
    assert metadata["source_type"] == source_type
    assert metadata["language"] == "en"
    assert metadata["duration"] == 10.0
    assert metadata["segment_index"] == 1
    assert metadata["start_time"] == 0.0
    assert metadata["end_time"] == 4.0


# 4. Verify segment numbering
def test_segment_numbering(mock_media):

    documents = engine.transcribe_media(
        "lecture.mp3",
        source_type="audio"
    )

    indices = [
        doc["metadata"]["segment_index"]
        for doc in documents
    ]

    assert indices == [1, 2]


# 5. Verify decoding configuration
def test_audio_decoding(mock_media):

    mock_decoder, _, _ = mock_media

    engine.transcribe_media(
        "lecture.mp4",
        source_type="video"
    )

    mock_decoder.assert_called_once_with(
        "lecture.mp4",
        sampling_rate=16000
    )


# 6. Verify stream validation
def test_stream_validation(mock_media):

    _, _, mock_validator = mock_media

    engine.transcribe_media(
        "lecture.mp4",
        source_type="video"
    )

    mock_validator.assert_called_once_with(
        "lecture.mp4"
    )


# 7. Verify initial prompt and model settings
def test_transcription_configuration(mock_media):

    _, mock_model, _ = mock_media

    prompt = "A machine learning lecture."

    engine.transcribe_media(
        "lecture.mp3",
        source_type="audio",
        initial_prompt=prompt
    )

    kwargs = mock_model.transcribe.call_args.kwargs

    assert kwargs["initial_prompt"] == prompt
    assert kwargs["beam_size"] == 5
    assert kwargs["vad_filter"] is True
    assert kwargs["task"] == "transcribe"


# 8. Reject unsupported source types
def test_invalid_source_type(mock_media):

    mock_decoder, _, _ = mock_media

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "lecture.pdf",
            source_type="pdf"
        )

    mock_decoder.assert_not_called()


# 9. Reject empty audio
def test_empty_audio(mock_media):

    mock_decoder, _, _ = mock_media

    mock_decoder.return_value = np.array(
        [],
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "lecture.mp3",
            source_type="audio"
        )


# 10. Reject excessive duration
def test_duration_limit(mock_media, monkeypatch):

    monkeypatch.setattr(
        engine,
        "MAX_MEDIA_DURATION",
        5
    )

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "lecture.mp4",
            source_type="video"
        )


# 11. Reject media containing no speech
def test_no_speech(mock_media):

    _, mock_model, _ = mock_media

    mock_model.transcribe.return_value = (
        [],
        SimpleNamespace(language="en")
    )

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "lecture.mp3",
            source_type="audio"
        )


# 12. Skip blank transcript segments
def test_blank_segments(mock_media):

    _, mock_model, _ = mock_media

    segments = [
        SimpleNamespace(
            text="   ",
            start=0.0,
            end=2.0
        ),
        SimpleNamespace(
            text="Valid speech.",
            start=2.0,
            end=5.0
        )
    ]

    mock_model.transcribe.return_value = (
        segments,
        SimpleNamespace(language="en")
    )

    documents = engine.transcribe_media(
        "lecture.mp3",
        source_type="audio"
    )

    assert len(documents) == 1
    assert documents[0]["text"] == "Valid speech."
    assert documents[0]["metadata"]["segment_index"] == 1


# 13. Verify timestamp correction
def test_timestamp_clamping(mock_media):

    _, mock_model, _ = mock_media

    segments = [
        SimpleNamespace(
            text="Sample speech.",
            start=-0.1,
            end=10.24
        )
    ]

    mock_model.transcribe.return_value = (
        segments,
        SimpleNamespace(language="en")
    )

    documents = engine.transcribe_media(
        "lecture.mp4",
        source_type="video"
    )

    metadata = documents[0]["metadata"]

    assert metadata["start_time"] == 0.0
    assert metadata["end_time"] == 10.0


# 14-17. Reject invalid timestamps
@pytest.mark.parametrize(
    "start,end",
    [
        (8.0, 4.0),
        (float("nan"), 5.0),
        (0.0, float("inf")),
        (11.0, 12.0)
    ]
)
def test_invalid_timestamps(
    mock_media,
    start,
    end
):

    _, mock_model, _ = mock_media

    segments = [
        SimpleNamespace(
            text="Sample speech.",
            start=start,
            end=end
        )
    ]

    mock_model.transcribe.return_value = (
        segments,
        SimpleNamespace(language="en")
    )

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "lecture.mp3",
            source_type="audio"
        )


# 18. Validate media with an audio stream
def test_audio_stream_exists(monkeypatch):

    mock_container = MagicMock()

    mock_container.streams.audio = [Mock()]

    mock_open = MagicMock()

    mock_open.return_value.__enter__.return_value = (
        mock_container
    )

    monkeypatch.setattr(
        engine.av,
        "open",
        mock_open
    )

    engine.validate_audio_stream("lecture.mp4")

    mock_open.assert_called_once_with(
        "lecture.mp4"
    )


# 19. Reject media without an audio stream
def test_missing_audio_stream(monkeypatch):

    mock_container = MagicMock()

    mock_container.streams.audio = []

    mock_open = MagicMock()

    mock_open.return_value.__enter__.return_value = (
        mock_container
    )

    monkeypatch.setattr(
        engine.av,
        "open",
        mock_open
    )

    with pytest.raises(
        ValueError,
        match="does not contain an audio stream"
    ):

        engine.validate_audio_stream("silent.mp4")


# 20. Ensure invalid media is not decoded
def test_validation_failure_stops_decoding(mock_media):

    mock_decoder, mock_model, mock_validator = mock_media

    mock_validator.side_effect = ValueError(
        "The uploaded media file does not "
        "contain an audio stream."
    )

    with pytest.raises(ValueError):

        engine.transcribe_media(
            "silent.mp4",
            source_type="video"
        )

    mock_decoder.assert_not_called()

    mock_model.transcribe.assert_not_called()