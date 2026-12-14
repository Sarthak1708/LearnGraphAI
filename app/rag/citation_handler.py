import re


CITATION_PATTERN = re.compile(
    r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]"
)

ALTERNATIVE_CITATION_PATTERN = re.compile(
    r"【\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*】"
    r"|［\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*］"
    r"|\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]"
)


def normalize_citations(answer: str) -> str:

    def replace_citation(match):

        content = next(
            group
            for group in match.groups()
            if group is not None
        )

        source_ids = re.split(r"[,;]", content)

        source_ids = [
            source_id.strip()
            for source_id in source_ids
        ]

        return "[" + ", ".join(source_ids) + "]"

    return ALTERNATIVE_CITATION_PATTERN.sub(
        replace_citation,
        answer
    )


def extract_citation_ids(answer: str) -> list[str]:

    answer = normalize_citations(answer)

    matches = CITATION_PATTERN.findall(answer)

    citation_ids = []

    for match in matches:

        references = match.split(",")

        for reference in references:

            source_id = reference.strip()

            if source_id not in citation_ids:

                citation_ids.append(source_id)

    return citation_ids


def validate_citations(
    answer: str,
    sources: list[dict]
) -> dict:

    cited_ids = extract_citation_ids(answer)

    source_map = {
        source["source_id"]: source
        for source in sources
    }

    invalid_ids = [
        source_id
        for source_id in cited_ids
        if source_id not in source_map
    ]

    cited_sources = [
        source_map[source_id]
        for source_id in cited_ids
        if source_id in source_map
    ]

    is_valid = (
        bool(cited_ids)
        and not invalid_ids
    )

    return {
        "is_valid": is_valid,
        "cited_ids": cited_ids,
        "invalid_ids": invalid_ids,
        "cited_sources": cited_sources
    }