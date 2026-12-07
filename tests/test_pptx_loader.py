import pytest

from pptx import Presentation
from pptx.util import Inches

from app.ingestion.pptx_loader import load_pptx


@pytest.fixture
def sample_pptx(tmp_path):

    presentation = Presentation()

    slide = presentation.slides.add_slide(
        presentation.slide_layouts[5]
    )

    slide.shapes.title.text = "Machine Learning"

    textbox = slide.shapes.add_textbox(
        Inches(1),
        Inches(2),
        Inches(6),
        Inches(1)
    )

    textbox.text = (
        "Machine learning learns patterns from data."
    )

    file_path = tmp_path / "sample.pptx"

    presentation.save(str(file_path))

    return file_path


def test_basic_extraction(sample_pptx):

    slides = load_pptx(str(sample_pptx))

    assert len(slides) == 1

    assert "Machine Learning" in slides[0]["text"]

    assert "learns patterns from data" in slides[0]["text"]


def test_metadata(sample_pptx):

    slides = load_pptx(str(sample_pptx))

    metadata = slides[0]["metadata"]

    assert metadata["source"] == "sample.pptx"

    assert metadata["source_type"] == "pptx"

    assert metadata["slide_number"] == 1


def test_multiple_slides(tmp_path):

    presentation = Presentation()

    for index in range(3):

        slide = presentation.slides.add_slide(
            presentation.slide_layouts[5]
        )

        slide.shapes.title.text = f"Slide {index + 1}"

    file_path = tmp_path / "multiple.pptx"

    presentation.save(str(file_path))

    slides = load_pptx(str(file_path))

    assert len(slides) == 3

    assert [
        slide["metadata"]["slide_number"]
        for slide in slides
    ] == [1, 2, 3]


def test_skip_empty_slide(tmp_path):

    presentation = Presentation()

    # First slide is empty
    presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    # Second slide contains text
    slide = presentation.slides.add_slide(
        presentation.slide_layouts[5]
    )

    slide.shapes.title.text = "PCA"

    file_path = tmp_path / "empty_slide.pptx"

    presentation.save(str(file_path))

    slides = load_pptx(str(file_path))

    assert len(slides) == 1

    assert slides[0]["metadata"]["slide_number"] == 2


def test_table_extraction(tmp_path):

    presentation = Presentation()

    slide = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    table = slide.shapes.add_table(
        2,
        2,
        Inches(1),
        Inches(1),
        Inches(6),
        Inches(2)
    ).table

    table.cell(0, 0).text = "Algorithm"
    table.cell(0, 1).text = "Learning Type"

    table.cell(1, 0).text = "K-Means"
    table.cell(1, 1).text = "Unsupervised"

    file_path = tmp_path / "table.pptx"

    presentation.save(str(file_path))

    slides = load_pptx(str(file_path))

    assert "Algorithm | Learning Type" in slides[0]["text"]

    assert "K-Means | Unsupervised" in slides[0]["text"]


def test_grouped_shapes(tmp_path):

    presentation = Presentation()

    slide = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    group = slide.shapes.add_group_shape()

    textbox = group.shapes.add_textbox(
        Inches(1),
        Inches(1),
        Inches(4),
        Inches(1)
    )

    textbox.text = "Grouped PCA explanation"

    nested_group = group.shapes.add_group_shape()

    nested_textbox = nested_group.shapes.add_textbox(
        Inches(1),
        Inches(2),
        Inches(4),
        Inches(1)
    )

    nested_textbox.text = "Nested eigenvalue explanation"

    file_path = tmp_path / "grouped.pptx"

    presentation.save(str(file_path))

    slides = load_pptx(str(file_path))

    assert "Grouped PCA explanation" in slides[0]["text"]

    assert "Nested eigenvalue explanation" in slides[0]["text"]


def test_missing_file(tmp_path):

    file_path = tmp_path / "missing.pptx"

    with pytest.raises(FileNotFoundError):

        load_pptx(str(file_path))


def test_invalid_extension(tmp_path):

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Invalid presentation",
        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        load_pptx(str(file_path))


def test_empty_presentation(tmp_path):

    presentation = Presentation()

    presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )

    file_path = tmp_path / "empty.pptx"

    presentation.save(str(file_path))

    with pytest.raises(
        ValueError,
        match="No readable text"
    ):

        load_pptx(str(file_path))