import re


def validate_citations(
    answer: str,
    sources: list[dict]
) -> dict:

    valid_source_ids = {
        source["source_id"]
        for source in sources
    }

    cited_ids = re.findall(
        r"\[(S\d+)\]",
        answer
    )

    cited_ids = list(dict.fromkeys(cited_ids))

    invalid_ids = [
        source_id
        for source_id in cited_ids
        if source_id not in valid_source_ids
    ]

    cited_sources = [
        source
        for source in sources
        if source["source_id"] in cited_ids
    ]

    is_valid = bool(cited_ids) and not invalid_ids

    return {
        "is_valid": is_valid,
        "cited_ids": cited_ids,
        "invalid_ids": invalid_ids,
        "cited_sources": cited_sources
    }