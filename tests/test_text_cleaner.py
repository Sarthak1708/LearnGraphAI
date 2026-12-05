from app.preprocessing.text_cleaner import (
    clean_text,
    clean_pages,
    detect_repeated_lines
)


def test_remove_page_label():

    text = "Page 12\nMachine Learning"

    result = clean_text(text)

    assert "Page 12" not in result
    assert "Machine Learning" in result


def test_remove_fraction_page_number():

    text = "Machine Learning\n1 / 98"

    result = clean_text(text)

    assert "1 / 98" not in result


def test_preserve_code_indentation():

    text = "def add(a, b):\n    return a + b"

    result = clean_text(text)

    assert result == text


def test_preserve_mathematical_expression():

    text = (
        "Mathematical Example\n"
        "Probability calculation\n"
        "1 / 98\n"
        "This is the result\n"
        "End of example"
    )

    result = clean_text(text)

    assert "1 / 98" in result


def test_repeated_header_detection():

    pages = [
        {"text": "Common Header\nMachine Learning"},
        {"text": "Common Header\nDeep Learning"},
        {"text": "Common Header\nNeural Networks"}
    ]

    repeated = detect_repeated_lines(pages)

    assert "Common Header" in repeated


def test_metadata_preservation():

    pages = [
        {
            "text": "Page 1\nMachine Learning",
            "metadata": {
                "source": "sample.pdf",
                "source_type": "pdf",
                "page_number": 1
            }
        }
    ]

    result = clean_pages(pages)

    assert result[0]["metadata"] == pages[0]["metadata"]
    assert result[0]["text"] == "Machine Learning"