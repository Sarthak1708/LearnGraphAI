from unittest.mock import Mock

import pytest

from app.ingestion import audio_loader


@pytest.fixture
def mock_audio(tmp_path, monkeypatch):

    file_path = tmp_path / "lecture.mp3"

    file_path.write_bytes(b"dummy audio")

    documents = [
        {
            "text": "Gradient descent minimizes loss.",
            "metadata": {
                "source": "lecture.mp3",
                "source_type": "audio"
            }
        }
    ]

    mock_engine = Mock(return_value=documents)

    monkeypatch.setattr(
        audio_loader,
        "transcribe_media",
        mock_engine
    )

    return file_path, mock_engine, documents


def test_audio_loader_delegation(mock_audio):

    file_path, mock_engine, documents = mock_audio

    result = audio_loader.load_audio(str(file_path))

    assert result == documents

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="audio",
        initial_prompt=None
    )


def test_audio_initial_prompt(mock_audio):

    file_path, mock_engine, _ = mock_audio

    prompt = "A lecture about machine learning."

    audio_loader.load_audio(
        str(file_path),
        initial_prompt=prompt
    )

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="audio",
        initial_prompt=prompt
    )


def test_missing_audio_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        audio_loader.load_audio(
            str(tmp_path / "missing.mp3")
        )


def test_unsupported_audio_format(tmp_path):

    file_path = tmp_path / "lecture.txt"

    file_path.write_text("Sample text")

    with pytest.raises(ValueError):

        audio_loader.load_audio(str(file_path))


def test_audio_file_size_limit(
    mock_audio,
    monkeypatch
):

    file_path, mock_engine, _ = mock_audio

    monkeypatch.setattr(
        audio_loader,
        "MAX_FILE_SIZE",
        1
    )

    with pytest.raises(ValueError):

        audio_loader.load_audio(str(file_path))

    mock_engine.assert_not_called()


@pytest.mark.parametrize(
    "extension",
    [
        ".mp3",
        ".wav",
        ".m4a",
        ".flac",
        ".ogg",
        ".MP3"
    ]
)
def test_supported_audio_formats(
    tmp_path,
    monkeypatch,
    extension
):

    file_path = tmp_path / f"lecture{extension}"

    file_path.write_bytes(b"dummy audio")

    mock_engine = Mock(return_value=[])

    monkeypatch.setattr(
        audio_loader,
        "transcribe_media",
        mock_engine
    )

    audio_loader.load_audio(str(file_path))

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="audio",
        initial_prompt=None
    )