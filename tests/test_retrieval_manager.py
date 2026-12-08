
from unittest.mock import patch

import pytest

from app.retrieval.retrieval_manager import (
    retrieve_documents
)


@patch(
    "app.retrieval.retrieval_manager.database_vector_search"
)
def test_dense_mode(mock_search):

    mock_search.return_value = [{"text": "Dense result"}]

    results = retrieve_documents(
        "PCA",
        "workspace-1",
        mode="dense"
    )

    assert results == [{"text": "Dense result"}]

    mock_search.assert_called_once_with(
        query="PCA",
        workspace_id="workspace-1",
        top_k=5
    )


@patch(
    "app.retrieval.retrieval_manager.hybrid_search"
)
def test_hybrid_mode(mock_search):

    mock_search.return_value = []

    retrieve_documents(
        "PCA",
        "workspace-1",
        mode="hybrid"
    )

    mock_search.assert_called_once_with(
        query="PCA",
        workspace_id="workspace-1",
        dense_k=20,
        keyword_k=20,
        top_k=5,
        rrf_k=60
    )


@patch(
    "app.retrieval.retrieval_manager.advanced_search"
)
def test_advanced_mode(mock_search):

    mock_search.return_value = []

    retrieve_documents(
        "PCA",
        "workspace-1",
        mode="advanced"
    )

    mock_search.assert_called_once_with(
        query="PCA",
        workspace_id="workspace-1",
        dense_k=20,
        keyword_k=20,
        fusion_k=20,
        top_k=5,
        rrf_k=60
    )


@patch(
    "app.retrieval.retrieval_manager.advanced_search"
)
def test_default_mode(mock_search):

    mock_search.return_value = []

    retrieve_documents(
        "PCA",
        "workspace-1"
    )

    mock_search.assert_called_once()


def test_invalid_mode():

    with pytest.raises(ValueError):

        retrieve_documents(
            "PCA",
            "workspace-1",
            mode="unknown"
        )


def test_empty_query():

    with pytest.raises(ValueError):

        retrieve_documents(
            " ",
            "workspace-1"
        )


def test_invalid_top_k():

    with pytest.raises(ValueError):

        retrieve_documents(
            "PCA",
            "workspace-1",
            top_k=0
        )


@patch(
    "app.retrieval.retrieval_manager.advanced_search"
)
def test_candidate_limit(mock_search):

    mock_search.return_value = []

    retrieve_documents(
        "PCA",
        "workspace-1",
        top_k=30,
        mode="advanced"
    )

    assert mock_search.call_args.kwargs["fusion_k"] == 30
