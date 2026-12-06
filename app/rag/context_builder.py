def build_context(
    results: list[dict]
) -> tuple[str, list[dict]]:

    context_blocks = []
    sources = []

    for index, result in enumerate(results, start=1):

        metadata = result["metadata"]

        source_id = f"S{index}"

        source_name = metadata.get(
            "source", "Unknown source"
        )

        page_number = metadata.get("page_number")

        text = result["text"]

        context_block = (
            f"[{source_id}]\n"
            f"Source: {source_name}\n"
            f"Page: {page_number}\n"
            f"Content:\n{text}"
        )

        context_blocks.append(context_block)

        sources.append({
            "source_id": source_id,
            "source": source_name,
            "page_number": page_number,
            "chunk_id": metadata.get("chunk_id"),
            "similarity_score": result["similarity_score"]
        })

    context = "\n\n---\n\n".join(context_blocks)

    return context, sources