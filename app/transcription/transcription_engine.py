from pathlib import Path
from math import isfinite
import av

from faster_whisper.audio import decode_audio

from app.transcription.whisper_model import (
    get_whisper_model
)


SAMPLING_RATE = 16000
MAX_MEDIA_DURATION = 30 * 60

def validate_audio_stream(file_path: str) -> None:

    with av.open(file_path) as container:

        if len(container.streams.audio) == 0:

            raise ValueError(
                "The uploaded media file does not "
                "contain an audio stream."
            )
        
def transcribe_media(
    file_path: str,
    source_type: str,
    initial_prompt: str | None = None
) -> list[dict]:

    path = Path(file_path)

    # Step 1: Validate source type
    if source_type not in {"audio", "video"}:
        raise ValueError(
            "Unsupported transcription source type."
        )

    # Step 2: Validate and decode audio stream

    validate_audio_stream(str(path))

    audio = decode_audio(
        str(path),
        sampling_rate=SAMPLING_RATE
    )

    # Step 3: Calculate duration
    duration = len(audio) / SAMPLING_RATE

    if duration <= 0:
        raise ValueError(
            "Audio file contains no readable samples."
        )

    if duration > MAX_MEDIA_DURATION:
        raise ValueError(
            "Audio duration exceeds 30 minutes."
        )

    # Step 4: Load cached Whisper model
    model = get_whisper_model()

    # Step 5: Generate transcript
    segments, info = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=True,
        task="transcribe",
        initial_prompt=initial_prompt
    )

    documents = []

    # Step 6: Process transcript segments
    for segment in segments:

        text = segment.text.strip()

        if not text:
            continue

        raw_start = float(segment.start)
        raw_end = float(segment.end)

        # Validate timestamps
        if not (
            isfinite(raw_start)
            and isfinite(raw_end)
        ):
            raise ValueError(
                "Non-finite audio timestamps detected."
            )

        if raw_end < raw_start:
            raise ValueError(
                "End timestamp precedes start timestamp."
            )

        # Clamp timestamps to valid boundaries
        start_time = max(
            0.0,
            min(raw_start, duration)
        )

        end_time = max(
            start_time,
            min(raw_end, duration)
        )

        if end_time <= start_time:
            raise ValueError(
                "Segment has no valid audio interval."
            )

        if (
            start_time != raw_start
            or end_time != raw_end
        ):
            print(
                f"Timestamp adjusted: "
                f"{raw_start:.2f}s - {raw_end:.2f}s "
                f"-> {start_time:.2f}s - {end_time:.2f}s"
            )

        # Step 7: Generate standardized metadata
        documents.append({
            "text": text,
            "metadata": {
                "source": path.name,
                "source_type": source_type,
                "segment_index": len(documents) + 1,
                "start_time": round(start_time, 2),
                "end_time": round(end_time, 2),
                "language": info.language,
                "duration": round(duration, 2)
            }
        })

    # Step 8: Validate transcription output
    if not documents:
        raise ValueError(
            "No speech could be extracted from audio."
        )

    return documents