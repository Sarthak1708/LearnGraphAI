import pytest

from app.utils.source_formatter import (
    format_timestamp,
    format_source_location,
    build_source_link,
    format_citation
)


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0, "00:00"),
        (59.9, "00:59"),
        (125, "02:05"),
        (3661, "01:01:01")
    ]
)
def test_format_timestamp(seconds, expected):

    assert format_timestamp(seconds) == expected


def test_invalid_timestamp():

    with pytest.raises(ValueError):

        format_timestamp(-10)


def test_pdf_location():

    metadata = {
        "source_type": "pdf",
        "page_number": 14
    }

    assert format_source_location(metadata) == "Page 14"


def test_pptx_location():

    metadata = {
        "source_type": "pptx",
        "slide_number": 5
    }

    assert format_source_location(metadata) == "Slide 5"


@pytest.mark.parametrize(
    "source_type",
    ["audio", "video", "youtube"]
)
def test_media_location(source_type):

    metadata = {
        "source_type": source_type,
        "start_time": 65.5,
        "end_time": 125.8
    }

    assert (
        format_source_location(metadata)
        == "01:05 - 02:05"
    )


def test_youtube_timestamp_link():

    metadata = {
        "source_type": "youtube",
        "source_url": (
            "https://www.youtube.com/watch?v=wtDDjBOfTZo"
        ),
        "start_time": 65.8
    }

    assert build_source_link(metadata) == (
        "https://www.youtube.com/watch"
        "?v=wtDDjBOfTZo&t=65s"
    )


def test_non_youtube_link():

    metadata = {
        "source_type": "pdf",
        "page_number": 14
    }

    assert build_source_link(metadata) is None


def test_complete_citation():

    source = {
        "source_id": "S1",
        "source": "notes.pdf",
        "source_type": "pdf",
        "location": "Page 14"
    }

    assert format_citation(source) == (
        "[S1] notes.pdf | Page 14"
    )