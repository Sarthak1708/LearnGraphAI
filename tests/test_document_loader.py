import pytest

from unittest.mock import Mock

from app.ingestion import document_loader


@pytest.mark.parametrize(
    "extension",
    [".pdf", ".pptx", ".PDF", ".PPTX"]
)
def test_document_routing(
    tmp_path,
    monkeypatch,
    extension
):

    file_path = tmp_path / f"sample{extension}"

    file_path.touch()

    expected = [
        {
            "text": "Machine learning content",
            "metadata": {}
        }
    ]

    mock_loader = Mock(return_value=expected)

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        extension.lower(),
        mock_loader
    )

    result = document_loader.load_document(
        str(file_path)
    )

    assert result == expected

    mock_loader.assert_called_once_with(
        str(file_path)
    )


def test_missing_document(tmp_path):

    file_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):

        document_loader.load_document(
            str(file_path)
        )


def test_unsupported_extension(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.touch()

    with pytest.raises(
        ValueError,
        match="Unsupported file format"
    ):

        document_loader.load_document(
            str(file_path)
        )


def test_empty_document(tmp_path, monkeypatch):

    file_path = tmp_path / "empty.pdf"

    file_path.touch()

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        ".pdf",
        Mock(return_value=[])
    )

    with pytest.raises(
        ValueError,
        match="No readable content"
    ):

        document_loader.load_document(
            str(file_path)
        )
from unittest.mock import Mock

from app.ingestion import document_loader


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
def test_audio_format_routing(
    tmp_path,
    monkeypatch,
    extension
):

    file_path = tmp_path / f"lecture{extension}"
    file_path.write_bytes(b"dummy audio")

    expected_documents = [
        {
            "text": "Gradient descent minimizes loss.",
            "metadata": {
                "source": file_path.name,
                "source_type": "audio"
            }
        }
    ]

    mock_loader = Mock(
        return_value=expected_documents
    )

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        extension.lower(),
        mock_loader
    )

    documents = document_loader.load_document(
        str(file_path)
    )

    assert documents == expected_documents

    mock_loader.assert_called_once_with(
        str(file_path),
        initial_prompt=None
    )


def test_audio_prompt_forwarding(
    tmp_path,
    monkeypatch
):

    file_path = tmp_path / "lecture.mp3"
    file_path.write_bytes(b"dummy audio")

    mock_loader = Mock(
        return_value=[
            {
                "text": "Gradient descent",
                "metadata": {
                    "source_type": "audio"
                }
            }
        ]
    )

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        ".mp3",
        mock_loader
    )

    prompt = "A lecture about machine learning."

    document_loader.load_document(
        str(file_path),
        initial_prompt=prompt
    )

    mock_loader.assert_called_once_with(
        str(file_path),
        initial_prompt=prompt
    )


def test_empty_audio_document(
    tmp_path,
    monkeypatch
):

    file_path = tmp_path / "lecture.mp3"
    file_path.write_bytes(b"dummy audio")

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        ".mp3",
        Mock(return_value=[])
    )

    with pytest.raises(ValueError):

        document_loader.load_document(
            str(file_path)
        )

from unittest.mock import Mock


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
def test_video_format_routing(
    tmp_path,
    monkeypatch,
    extension
):

    file_path = tmp_path / f"lecture{extension}"

    file_path.touch()

    documents = [
        {
            "text": "Overfitting and underfitting.",
            "metadata": {
                "source": file_path.name,
                "source_type": "video"
            }
        }
    ]

    mock_loader = Mock(return_value=documents)

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        extension.lower(),
        mock_loader
    )

    result = document_loader.load_document(
        str(file_path)
    )

    assert result == documents

    mock_loader.assert_called_once_with(
        str(file_path),
        initial_prompt=None
    )


def test_video_prompt_forwarding(
    tmp_path,
    monkeypatch
):

    file_path = tmp_path / "lecture.mp4"

    file_path.touch()

    mock_loader = Mock(
        return_value=[
            {
                "text": "Bias-variance trade-off.",
                "metadata": {
                    "source_type": "video"
                }
            }
        ]
    )

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        ".mp4",
        mock_loader
    )

    prompt = "A lecture about overfitting."

    document_loader.load_document(
        str(file_path),
        initial_prompt=prompt
    )

    mock_loader.assert_called_once_with(
        str(file_path),
        initial_prompt=prompt
    )


def test_empty_video_content(
    tmp_path,
    monkeypatch
):

    file_path = tmp_path / "lecture.mp4"

    file_path.touch()

    monkeypatch.setitem(
        document_loader.SUPPORTED_LOADERS,
        ".mp4",
        Mock(return_value=[])
    )

    with pytest.raises(
        ValueError,
        match="No readable content"
    ):

        document_loader.load_document(
            str(file_path)
        )

@pytest.mark.parametrize(
    "url",
    [
        "https://youtu.be/wtDDjBOfTZo",
        "https://www.youtube.com/watch?v=wtDDjBOfTZo",
        "https://youtube.com/shorts/wtDDjBOfTZo",
        "https://youtube.com/embed/wtDDjBOfTZo",
        "https://youtube.com/live/wtDDjBOfTZo",
        "youtu.be/wtDDjBOfTZo"
    ]
)
def test_youtube_url_routing(monkeypatch, url):

    documents = [
        {
            "text": "Machine learning lecture.",
            "metadata": {
                "source_type": "youtube"
            }
        }
    ]

    mock_loader = Mock(return_value=documents)

    monkeypatch.setattr(
        document_loader,
        "load_youtube",
        mock_loader
    )

    result = document_loader.load_document(url)

    assert result == documents

    mock_loader.assert_called_once_with(url)


def test_unsupported_web_url():

    with pytest.raises(
        ValueError,
        match="Unsupported or invalid source URL"
    ):

        document_loader.load_document(
            "https://google.com"
        )


def test_empty_youtube_content(monkeypatch):

    monkeypatch.setattr(
        document_loader,
        "load_youtube",
        Mock(return_value=[])
    )

    with pytest.raises(
        ValueError,
        match="No readable content"
    ):

        document_loader.load_document(
            "https://youtu.be/wtDDjBOfTZo"
        )