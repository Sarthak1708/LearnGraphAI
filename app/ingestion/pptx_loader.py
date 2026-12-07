from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE


MAX_SLIDES = 100


def extract_shape_text(shape) -> list[str]:

    text_blocks = []

    # Handle grouped shapes recursively
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:

        for child_shape in shape.shapes:
            text_blocks.extend(
                extract_shape_text(child_shape)
            )

        return text_blocks

    # Extract text from titles and text boxes
    if shape.has_text_frame:

        text = shape.text_frame.text.strip()

        if text:
            text_blocks.append(text)

    # Extract text from tables
    if shape.has_table:

        for row in shape.table.rows:

            cells = [
                cell.text.strip()
                for cell in row.cells
            ]

            if any(cells):
                text_blocks.append(" | ".join(cells))

    return text_blocks


def load_pptx(file_path: str) -> list[dict]:

    path = Path(file_path)

    # Validate file existence
    if not path.is_file():
        raise FileNotFoundError(
            f"PowerPoint file not found: {file_path}"
        )

    # Validate file extension
    if path.suffix.lower() != ".pptx":
        raise ValueError(
            "Only .pptx files are supported."
        )

    # Load presentation
    presentation = Presentation(str(path))

    # Validate presentation size
    if len(presentation.slides) > MAX_SLIDES:
        raise ValueError(
            f"Presentation exceeds {MAX_SLIDES} slides."
        )

    slides = []

    # Process each slide
    for slide_number, slide in enumerate(
        presentation.slides,
        start=1
    ):

        text_blocks = []

        # Extract text from every shape
        for shape in slide.shapes:

            text_blocks.extend(
                extract_shape_text(shape)
            )

        slide_text = "\n\n".join(text_blocks).strip()

        # Skip slides without readable text
        if not slide_text:
            continue

        slides.append({
            "text": slide_text,
            "metadata": {
                "source": path.name,
                "source_type": "pptx",
                "slide_number": slide_number
            }
        })

    if not slides:
        raise ValueError(
            "No readable text found in the presentation."
        )

    return slides