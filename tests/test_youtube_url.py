import pytest

from app.utils.youtube_url import (
    extract_video_id,
    normalize_youtube_url
)


VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}",
        f"https://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://youtube.com/shorts/{VIDEO_ID}",
        f"https://youtube.com/embed/{VIDEO_ID}",
        f"https://youtube.com/live/{VIDEO_ID}",
        f"youtube.com/watch?v={VIDEO_ID}",
        f"youtu.be/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?t=120",
        f"https://youtube.com/watch?v={VIDEO_ID}&t=60",
        f"  https://youtu.be/{VIDEO_ID}  "
    ]
)
def test_valid_youtube_urls(url):

    assert extract_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        None,
        "https://google.com",
        "https://youtube.com.fake.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch",
        "https://youtube.com/watch?v=abc",
        "https://youtu.be/",
        "https://youtu.be/invalid!id1",
        "https://youtube.com/playlist?list=12345",
        "ftp://youtu.be/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ/extra",
        "https://user:password@youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ&v=abcdefghijk"
    ]
)
def test_invalid_youtube_urls(url):

    with pytest.raises(ValueError):

        extract_video_id(url)


def test_url_normalization():

    url = (
        f"https://youtu.be/{VIDEO_ID}?t=120"
    )

    expected = (
        f"https://www.youtube.com/watch?v={VIDEO_ID}"
    )

    assert normalize_youtube_url(url) == expected


def test_normalization_idempotency():

    url = f"https://youtu.be/{VIDEO_ID}"

    normalized = normalize_youtube_url(url)

    assert (
        normalize_youtube_url(normalized)
        == normalized
    )