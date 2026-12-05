import json
from pathlib import Path


def save_chunks(
    chunks: list[dict],
    output_path: str
) -> None:
    """
    Save processed chunks to a JSON file.
    """

    path = Path(output_path)

    # Create the output directory if it does not exist
    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write chunks into the JSON file
    with path.open("w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nChunks saved successfully: {path}")


def load_chunks(input_path: str) -> list[dict]:
    """
    Load previously processed chunks from JSON.
    """

    path = Path(input_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Chunk file not found: {input_path}"
        )

    with path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    return chunks