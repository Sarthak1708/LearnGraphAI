
from functools import lru_cache

from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_reranker_model():

    model = CrossEncoder(
        MODEL_NAME,
        device="cpu",
        max_length=512
    )

    return model
