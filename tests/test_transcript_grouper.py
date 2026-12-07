import pytest

from app.preprocessing.transcript_grouper import (
    group_transcript_segments
)


# Helper function to create simulated transcript segments
def make_segment(index, text, start, end):

    return {
        "text": text,
        "metadata": {
            "source": "lecture.mp3",
            "source_type": "audio",
            "segment_index": index,
            "start_time": start,
            "end_time": end,
            "language": "en",
            "duration": 180.0
        }
    }


@pytest.fixture
def sample_segments():

    return [
        make_segment(
            1, "Gradient descent minimizes loss.", 0, 10
        ),
        make_segment(
            2, "Learning rate controls step size.", 10, 20
        ),
        make_segment(
            3, "Batch gradient descent uses all samples.", 20, 30
        ),
        make_segment(
            4, "SGD updates weights using one sample.", 30, 40
        )
    ]


def test_basic_grouping(sample_segments):

    groups = group_transcript_segments(
        sample_segments
    )

    assert len(groups) == 1

    assert "Gradient descent" in groups[0]["text"]
    assert "SGD" in groups[0]["text"]


def test_timestamp_preservation(sample_segments):

    groups = group_transcript_segments(
        sample_segments
    )

    metadata = groups[0]["metadata"]

    assert metadata["start_time"] == 0
    assert metadata["end_time"] == 40


def test_metadata_preservation(sample_segments):

    groups = group_transcript_segments(
        sample_segments
    )

    metadata = groups[0]["metadata"]

    assert metadata["source"] == "lecture.mp3"
    assert metadata["source_type"] == "audio"
    assert metadata["language"] == "en"
    assert metadata["duration"] == 180.0
    assert metadata["group_index"] == 1
    assert metadata["segment_count"] == 4

    assert "segment_index" not in metadata


def test_character_limit(sample_segments):

    groups = group_transcript_segments(
        sample_segments,
        max_chars=80,
        overlap_segments=0
    )

    assert len(groups) > 1

    assert all(
        len(group["text"]) <= 80
        for group in groups
    )


def test_duration_limit(sample_segments):

    groups = group_transcript_segments(
        sample_segments,
        max_duration=20,
        overlap_segments=0
    )

    assert len(groups) == 2

    for group in groups:

        metadata = group["metadata"]

        duration = (
            metadata["end_time"]
            - metadata["start_time"]
        )

        assert duration <= 20


def test_segment_overlap(sample_segments):

    groups = group_transcript_segments(
        sample_segments,
        max_duration=20,
        overlap_segments=1
    )

    assert len(groups) == 3

    first_indices = groups[0]["metadata"][
        "segment_indices"
    ]

    second_indices = groups[1]["metadata"][
        "segment_indices"
    ]

    assert first_indices == [1, 2]
    assert second_indices == [2, 3]


def test_no_overlap(sample_segments):

    groups = group_transcript_segments(
        sample_segments,
        max_duration=20,
        overlap_segments=0
    )

    first_indices = groups[0]["metadata"][
        "segment_indices"
    ]

    second_indices = groups[1]["metadata"][
        "segment_indices"
    ]

    assert set(first_indices).isdisjoint(
        second_indices
    )


def test_large_timestamp_gap():

    segments = [
        make_segment(1, "First topic", 0, 5),
        make_segment(2, "Second topic", 30, 35)
    ]

    groups = group_transcript_segments(
        segments,
        max_gap=10
    )

    assert len(groups) == 2


def test_all_segments_preserved(sample_segments):

    groups = group_transcript_segments(
        sample_segments,
        max_duration=20,
        overlap_segments=1
    )

    collected_indices = set()

    for group in groups:

        collected_indices.update(
            group["metadata"]["segment_indices"]
        )

    assert collected_indices == {1, 2, 3, 4}


def test_empty_input():

    assert group_transcript_segments([]) == []


def test_empty_segments():

    segments = [
        make_segment(1, "   ", 0, 5),
        make_segment(2, "Machine learning", 5, 10)
    ]

    groups = group_transcript_segments(
        segments
    )

    assert len(groups) == 1
    assert groups[0]["text"] == "Machine learning"

    assert groups[0]["metadata"][
        "segment_indices"
    ] == [2]


def test_oversized_single_segment():

    segments = [
        make_segment(1, "A" * 1200, 0, 10)
    ]

    groups = group_transcript_segments(
        segments,
        max_chars=1000
    )

    # Preserve oversized segments without losing text.
    # The downstream chunker will split them.

    assert len(groups) == 1
    assert len(groups[0]["text"]) == 1200


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chars": 0},
        {"max_duration": 0},
        {"max_gap": -1},
        {"overlap_segments": -1}
    ]
)
def test_invalid_configuration(
    sample_segments,
    kwargs
):

    with pytest.raises(ValueError):

        group_transcript_segments(
            sample_segments,
            **kwargs
        )