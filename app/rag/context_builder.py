from app.utils.source_formatter import (
    format_source_location,
    build_source_link
)


def build_context(
    retrieved_chunks: list[dict]
) -> tuple[str, list[dict]]:

    context_blocks = []

    sources = []

    for index, result in enumerate(
        retrieved_chunks,
        start=1
    ):

        metadata = result["metadata"]

        source_id = f"S{index}"

        source_name = metadata.get(
            "source",
            "Unknown source"
        )

        source_type = metadata.get(
            "source_type",
            "pdf"
        )

        # Preserve backward compatibility
        # with older PDF metadata
        metadata = {
            **metadata,
            "source_type": source_type
        }

        location = format_source_location(
            metadata
        )

        source_link = build_source_link(
            metadata
        )

        # Construct context for the LLM
        lines = [
            f"[{source_id}]",
            f"Source: {source_name}",
            f"Source type: {source_type}",
            f"Location: {location}"
        ]

        if source_link:

            lines.append(
                f"Source URL: {source_link}"
            )

        lines.extend([
            "Content:",
            result["text"]
        ])

        context_block = "\n".join(lines)

        context_blocks.append(context_block)

        # Construct structured citation metadata
        source_record = {
            "source_id": source_id,
            "source": source_name,
            "source_type": source_type,
            "location": location,
            "page_number": metadata.get(
                "page_number"
            ),
            "slide_number": metadata.get(
                "slide_number"
            ),
            "start_time": metadata.get(
                "start_time"
            ),
            "end_time": metadata.get(
                "end_time"
            ),
            "source_url": source_link,
            "chunk_id": metadata.get(
                "chunk_id"
            ),
            "document_id": metadata.get(
                "document_id"
            ),
            "similarity_score": result.get(
                "similarity_score"
            )
        }

        sources.append(source_record)

    context = "\n\n---\n\n".join(
        context_blocks
    )

    return context, sources