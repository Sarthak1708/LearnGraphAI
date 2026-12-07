from app.rag.citation_handler import (
    extract_citation_ids,
    validate_citations
)

from app.utils.source_formatter import (
    format_citation
)


sources = [
    {
        "source_id": "S1",
        "source": "PML_CME_Notes.pdf",
        "source_type": "pdf",
        "location": "Page 14"
    },
    {
        "source_id": "S2",
        "source": "sample_ml.pptx",
        "source_type": "pptx",
        "location": "Slide 5"
    },
    {
        "source_id": "S3",
        "source": "sample_gradient_descent.mp3",
        "source_type": "audio",
        "location": "00:00 - 00:54"
    },
    {
        "source_id": "S4",
        "source": "overfitting_vs_underfitting_sample.mp4",
        "source_type": "video",
        "location": "00:00 - 00:57"
    },
    {
        "source_id": "S5",
        "source": "YouTube: wtDDjBOfTZo",
        "source_type": "youtube",
        "location": "00:51 - 01:40",
        "source_url": (
            "https://www.youtube.com/watch"
            "?v=wtDDjBOfTZo&t=51s"
        )
    }
]


test_cases = [
    ("Answer [S1]", True),
    ("Answer [S1][S2]", True),
    ("Answer [S1, S2, S3]", True),
    ("Answer [S1, S1]", True),
    ("Answer [S4, S5]", True),
    ("Answer [S99]", False),
    ("Answer [S1, S99]", False),
    ("Answer without citations", False),
    ("Answer [S1, S2", False),
    ("Answer [ S1 , S2 ]", True)
]


passed = 0


for index, (answer, expected) in enumerate(
    test_cases,
    start=1
):

    print("\n" + "=" * 60)

    print(f"TEST {index}")
    print(f"Answer: {answer}")

    result = validate_citations(
        answer,
        sources
    )

    print(
        "Extracted IDs:",
        extract_citation_ids(answer)
    )

    print(
        "Invalid IDs:",
        result["invalid_ids"]
    )

    print(
        "Validation:",
        result["is_valid"]
    )

    assert result["is_valid"] == expected

    if result["is_valid"]:

        print("\nCited sources:")

        for source in result["cited_sources"]:

            print(format_citation(source))

    passed += 1

    print("PASSED")


print("\n" + "=" * 60)

print(
    f"CITATION TESTS PASSED: "
    f"{passed}/{len(test_cases)}"
)