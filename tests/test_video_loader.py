from unittest.mock import Mock

import pytest

from app.ingestion import video_loader


@pytest.fixture
def mock_video(tmp_path, monkeypatch):

    file_path = tmp_path / "lecture.mp4"

    file_path.write_bytes(b"dummy video")

    documents = [
        {
            "text": "Overfitting reduces generalization.",
            "metadata": {
                "source": "lecture.mp4",
                "source_type": "video",
                "start_time": 0.0,
                "end_time": 10.0
            }
        }
    ]

    mock_engine = Mock(return_value=documents)

    monkeypatch.setattr(
        video_loader,
        "transcribe_media",
        mock_engine
    )

    return file_path, mock_engine, documents


def test_video_loader_delegation(mock_video):

    file_path, mock_engine, documents = mock_video

    result = video_loader.load_video(str(file_path))

    assert result == documents

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="video",
        initial_prompt=None
    )


def test_video_initial_prompt(mock_video):

    file_path, mock_engine, _ = mock_video

    prompt = "A lecture about overfitting."

    video_loader.load_video(
        str(file_path),
        initial_prompt=prompt
    )

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="video",
        initial_prompt=prompt
    )


def test_missing_video_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        video_loader.load_video(
            str(tmp_path / "missing.mp4")
        )


def test_unsupported_video_format(tmp_path):

    file_path = tmp_path / "lecture.txt"

    file_path.write_text("Sample text")

    with pytest.raises(ValueError):

        video_loader.load_video(str(file_path))


def test_video_file_size_limit(
    mock_video,
    monkeypatch
):

    file_path, mock_engine, _ = mock_video

    monkeypatch.setattr(
        video_loader,
        "MAX_VIDEO_FILE_SIZE",
        1
    )

    with pytest.raises(ValueError):

        video_loader.load_video(str(file_path))

    mock_engine.assert_not_called()


@pytest.mark.parametrize(
    "extension",
    [
        ".mp4",
        ".mkv",
        ".mov",
        ".avi",
        ".webm",
        ".MP4"
    ]
)
def test_supported_video_formats(
    tmp_path,
    monkeypatch,
    extension
):

    file_path = tmp_path / f"lecture{extension}"

    file_path.write_bytes(b"dummy video")

    mock_engine = Mock(return_value=[])

    monkeypatch.setattr(
        video_loader,
        "transcribe_media",
        mock_engine
    )

    video_loader.load_video(str(file_path))

    mock_engine.assert_called_once_with(
        file_path=str(file_path),
        source_type="video",
        initial_prompt=None
    )