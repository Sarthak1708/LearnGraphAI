
from app.utils.source_formatter import (
    format_source_location,
    build_source_link
)


def build_context(
    retrieved_chunks: list[dict]
) -> tuple[str, list[dict]]:

    context_blocks = []
    sources = []

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1
    ):

        metadata = dict(chunk["metadata"])

        source_id = f"S{index}"

        source_name = metadata.get(
            "source",
            "Unknown source"
        )

        source_type = metadata.get(
            "source_type",
            "pdf"
        )

        metadata["source_type"] = source_type

        location = format_source_location(metadata)

        source_url = build_source_link(metadata)

        lines = [
            f"[{source_id}]",
            f"Source: {source_name}",
            f"Source type: {source_type}",
            f"Location: {location}"
        ]

        if source_url:
            lines.append(
                f"Source URL: {source_url}"
            )

        lines.extend([
            "Content:",
            chunk["text"]
        ])

        context_blocks.append(
            "\n".join(lines)
        )

        sources.append({
            "source_id": source_id,
            "source": source_name,
            "source_type": source_type,
            "location": location,

            "page_number": metadata.get("page_number"),
            "slide_number": metadata.get("slide_number"),

            "start_time": metadata.get("start_time"),
            "end_time": metadata.get("end_time"),

            "source_url": source_url,

            "chunk_id": metadata.get("chunk_id"),
            "document_id": metadata.get("document_id"),

            "similarity_score": chunk.get(
                "similarity_score"
            ),

            "keyword_score": chunk.get(
                "keyword_score"
            ),

            "rrf_score": chunk.get(
                "rrf_score"
            ),

            "reranker_score": chunk.get(
                "reranker_score"
            ),

            "original_rank": chunk.get(
                "original_rank"
            ),

            "reranked_rank": chunk.get(
                "reranked_rank"
            )
        })

    context = "\n\n---\n\n".join(context_blocks)

    return context, sources
