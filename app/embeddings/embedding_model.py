from sentence_transformers import SentenceTransformer
from functools import lru_cache


MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load and cache the BGE-small embedding model.
    """

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    return model