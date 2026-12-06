import numpy as np
import pytest

from unittest.mock import Mock

from app.embeddings import embedding_generator


@pytest.fixture
def fake_model(monkeypatch):

    model = Mock()

    model.max_seq_length = 512

    model.tokenizer.encode.return_value = [1, 2, 3]

    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0

    model.encode.side_effect = (
        lambda texts, **kwargs:
        np.tile(vector, (len(texts), 1))
    )

    monkeypatch.setattr(
        embedding_generator,
        "get_embedding_model",
        lambda: model
    )

    return model


def test_embedding_shape(fake_model):

    chunks = [
        {"text": "Machine learning"},
        {"text": "Deep learning"}
    ]

    embeddings = embedding_generator.generate_embeddings(
        chunks
    )

    assert embeddings.shape == (2, 384)


def test_normalized_embeddings(fake_model):

    chunks = [{"text": "Principal Component Analysis"}]

    embeddings = embedding_generator.generate_embeddings(
        chunks
    )

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0)


def test_empty_chunks():

    with pytest.raises(ValueError):

        embedding_generator.generate_embeddings([])


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        embedding_generator.generate_embeddings(
            [{"text": "PCA"}],
            batch_size=0
        )


def test_token_limit(fake_model):

    fake_model.tokenizer.encode.return_value = (
        [1] * 513
    )

    with pytest.raises(ValueError):

        embedding_generator.generate_embeddings(
            [{"text": "Oversized chunk"}]
        )

    fake_model.encode.assert_not_called()