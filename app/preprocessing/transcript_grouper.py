def group_transcript_segments(
    segments: list[dict],
    max_chars: int = 1000,
    max_duration: float = 60.0,
    max_gap: float = 10.0,
    overlap_segments: int = 1
) -> list[dict]:

    if max_chars <= 0 or max_duration <= 0:
        raise ValueError(
            "Group limits must be positive."
        )

    if max_gap < 0 or overlap_segments < 0:
        raise ValueError(
            "Gap and overlap cannot be negative."
        )

    if not segments:
        return []

    groups = []
    current_group = []

    def create_group(items):

        text = " ".join(
            item["text"] for item in items
        )

        metadata = items[0]["metadata"].copy()

        metadata.pop("segment_index", None)

        metadata.update({
            "group_index": len(groups) + 1,
            "start_time": items[0]["metadata"]["start_time"],
            "end_time": items[-1]["metadata"]["end_time"],
            "segment_count": len(items),
            "segment_indices": [
                item["metadata"]["segment_index"]
                for item in items
            ]
        })

        return {
            "text": text,
            "metadata": metadata
        }

    def fits_group(items, new_segment):

        if not items:
            return True

        combined = items + [new_segment]

        total_chars = len(
            " ".join(item["text"] for item in combined)
        )

        duration = (
            new_segment["metadata"]["end_time"]
            - items[0]["metadata"]["start_time"]
        )

        gap = (
            new_segment["metadata"]["start_time"]
            - items[-1]["metadata"]["end_time"]
        )

        return (
            total_chars <= max_chars
            and duration <= max_duration
            and gap <= max_gap
        )

    for segment in segments:

        if not segment["text"].strip():
            continue

        if not fits_group(current_group, segment):

            groups.append(
                create_group(current_group)
            )

            # Retain previous segments as overlap
            if overlap_segments > 0:

                current_group = current_group[
                    -overlap_segments:
                ]

            else:
                current_group = []

            # Remove overlap if it violates limits
            while current_group and not fits_group(
                current_group, segment
            ):
                current_group.pop(0)

        current_group.append(segment)

    if current_group:

        groups.append(
            create_group(current_group)
        )

    return groups