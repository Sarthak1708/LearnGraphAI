
from time import perf_counter

import numpy as np
import torch

from app.retrieval.reranker_model import get_reranker_model


start = perf_counter()

model = get_reranker_model()

load_time = perf_counter() - start

query = "How does learning rate affect gradient descent?"

documents = [
    "Gradient descent is an optimization algorithm.",

    "A very high learning rate can overshoot the minimum, "
    "while a very low learning rate makes training slow.",

    "Random forests combine multiple decision trees.",

    "Principal Component Analysis reduces dimensionality.",

    "The learning rate controls the size of weight updates "
    "during gradient descent."
]

pairs = [
    (query, document)
    for document in documents
]

start = perf_counter()

scores = model.predict(
    pairs,
    batch_size=8,
    show_progress_bar=False,
    activation_fn=torch.nn.Identity(),
    convert_to_numpy=True
)

elapsed = perf_counter() - start

assert len(scores) == len(documents)
assert np.isfinite(scores).all()

ranked = sorted(
    zip(documents, scores),
    key=lambda item: float(item[1]),
    reverse=True
)

print("=" * 60)
print("LEARNGRAPH AI - RERANKER MODEL TEST")
print("=" * 60)

print(f"Model load time: {load_time:.4f} seconds")
print(f"Inference time: {elapsed:.4f} seconds")
print(f"Model cached: {model is get_reranker_model()}")

print(f"\nQuery: {query}")

for rank, (document, score) in enumerate(ranked, start=1):

    print("\n" + "-" * 60)
    print(f"Rank: {rank}")
    print(f"Score: {float(score):.6f}")
    print(f"Document: {document}")
