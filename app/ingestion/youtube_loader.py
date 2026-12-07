from math import isfinite

from youtube_transcript_api import YouTubeTranscriptApi

from youtube_transcript_api import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    RequestBlocked,
    IpBlocked,
    CouldNotRetrieveTranscript
)

from app.utils.youtube_url import (
    extract_video_id,
    normalize_youtube_url
)


MAX_TRANSCRIPT_DURATION = 30 * 60

PREFERRED_LANGUAGES = [
    "en",
    "en-US",
    "en-GB",
    "en-IN"
]


class YouTubeIngestionError(Exception):
    """Raised when YouTube captions cannot be retrieved."""


def fetch_youtube_transcript(video_id: str):

    api = YouTubeTranscriptApi()

    try:

        transcript_list = api.list(video_id)

        # Prefer manually created English captions
        try:

            selected_transcript = (
                transcript_list.find_manually_created_transcript(
                    PREFERRED_LANGUAGES
                )
            )

        except NoTranscriptFound:

            # Fall back to generated English captions
            selected_transcript = (
                transcript_list.find_generated_transcript(
                    PREFERRED_LANGUAGES
                )
            )

        return selected_transcript.fetch()

    except TranscriptsDisabled as error:

        raise YouTubeIngestionError(
            "Captions are disabled for this video. "
            "Please upload an authorized audio or video file."
        ) from error

    except NoTranscriptFound as error:

        raise YouTubeIngestionError(
            "No supported English captions were found. "
            "Please select another video or upload "
            "an authorized media file."
        ) from error

    except VideoUnavailable as error:

        raise YouTubeIngestionError(
            "The YouTube video is unavailable."
        ) from error

    except (RequestBlocked, IpBlocked) as error:

        raise YouTubeIngestionError(
            "YouTube has restricted transcript requests. "
            "Please try again later or upload "
            "an authorized media file."
        ) from error

    except CouldNotRetrieveTranscript as error:

        raise YouTubeIngestionError(
            "Unable to retrieve the YouTube transcript."
        ) from error


def load_youtube(url: str) -> list[dict]:

    # Validate and normalize URL
    video_id = extract_video_id(url)

    source_url = normalize_youtube_url(url)

    # Retrieve preferred captions
    transcript = fetch_youtube_transcript(video_id)

    documents = []

    for snippet in transcript:

        text = snippet.text.strip()

        if not text:
            continue

        start_time = float(snippet.start)

        duration = float(snippet.duration)

        end_time = start_time + duration

        # Validate finite timestamps
        if not all(
            isfinite(value)
            for value in [
                start_time,
                duration,
                end_time
            ]
        ):

            raise ValueError(
                "Non-finite YouTube timestamps detected."
            )

        if start_time < 0 or duration <= 0:

            raise ValueError(
                "Invalid YouTube transcript timestamps."
            )

        documents.append(
            {
                "text": text,
                "metadata": {
                    "source": f"YouTube: {video_id}",
                    "source_type": "youtube",
                    "video_id": video_id,
                    "source_url": source_url,
                    "segment_index": len(documents) + 1,
                    "start_time": round(start_time, 3),
                    "end_time": round(end_time, 3),
                    "language": transcript.language_code,
                    "is_generated": transcript.is_generated
                }
            }
        )

    if not documents:

        raise ValueError(
            "No readable YouTube transcript found."
        )

    # Ensure chronological ordering
    documents.sort(
        key=lambda doc: doc["metadata"]["start_time"]
    )

    transcript_duration = max(
        doc["metadata"]["end_time"]
        for doc in documents
    )

    if transcript_duration > MAX_TRANSCRIPT_DURATION:

        raise ValueError(
            "YouTube transcript exceeds the "
            "30-minute limit."
        )

    # Standardize metadata
    for index, document in enumerate(documents):

        document["metadata"]["segment_index"] = index + 1

        document["metadata"]["duration"] = (
            transcript_duration
        )

    return documents