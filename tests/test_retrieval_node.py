
from unittest.mock import patch

from app.agents.state import create_initial_state
from app.agents.nodes.retrieval_node import retrieval_node


MODULE = "app.agents.nodes.retrieval_node"


def sample_chunks():

    return [
        {
            "text": "PCA reduces dimensionality.",
            "metadata": {
                "chunk_id": "chunk-1",
                "source": "ml.pdf",
                "source_type": "pdf",
                "page_number": 14
            }
        }
    ]


@patch(f"{MODULE}.build_context")
@patch(f"{MODULE}.retrieve_documents")
def test_successful_retrieval(
    mock_retrieve,
    mock_context
):

    chunks = sample_chunks()

    mock_retrieve.return_value = chunks

    mock_context.return_value = (
        "Formatted PCA context",
        [{"source_id": "S1"}]
    )

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    result = retrieval_node(state)

    assert result["retrieved_chunks"] == chunks
    assert result["context"] == "Formatted PCA context"
    assert result["sources"] == [{"source_id": "S1"}]
    assert result["status"] == "pending"

    assert result["execution_trace"] == [
        "retrieve"
    ]


@patch(f"{MODULE}.build_context")
@patch(f"{MODULE}.retrieve_documents")
def test_retrieval_uses_search_query(
    mock_retrieve,
    mock_context
):

    mock_retrieve.return_value = sample_chunks()

    mock_context.return_value = (
        "Context",
        []
    )

    state = create_initial_state(
        "Original question",
        "workspace-1",
        retrieval_mode="hybrid",
        top_k=10
    )

    state["search_query"] = "Rewritten query"

    retrieval_node(state)

    mock_retrieve.assert_called_once_with(
        query="Rewritten query",
        workspace_id="workspace-1",
        top_k=10,
        mode="hybrid"
    )


@patch(f"{MODULE}.build_context")
@patch(f"{MODULE}.retrieve_documents")
def test_empty_retrieval(
    mock_retrieve,
    mock_context
):

    mock_retrieve.return_value = []

    state = create_initial_state(
        "Unknown topic",
        "workspace-1"
    )

    result = retrieval_node(state)

    assert result["retrieved_chunks"] == []
    assert result["context"] == ""
    assert result["sources"] == []
    assert result["status"] == "pending"

    mock_context.assert_not_called()


@patch(f"{MODULE}.retrieve_documents")
def test_retrieval_error(mock_retrieve):

    mock_retrieve.side_effect = RuntimeError(
        "Database unavailable"
    )

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    result = retrieval_node(state)

    assert result["status"] == "retrieval_error"
    assert result["retrieved_chunks"] == []

    assert result["execution_trace"] == [
        "retrieve_failed"
    ]


@patch(f"{MODULE}.build_context")
@patch(f"{MODULE}.retrieve_documents")
def test_context_builder_error(
    mock_retrieve,
    mock_context
):

    mock_retrieve.return_value = sample_chunks()

    mock_context.side_effect = ValueError(
        "Invalid metadata"
    )

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    result = retrieval_node(state)

    assert result["status"] == "retrieval_error"
    assert result["context"] == ""


@patch(f"{MODULE}.retrieve_documents")
def test_accumulated_retrieval_time(mock_retrieve):

    mock_retrieve.return_value = []

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["retrieval_time"] = 2.0

    result = retrieval_node(state)

    assert result["retrieval_time"] >= 2.0


@patch(f"{MODULE}.retrieve_documents")
def test_reset_previous_relevance(mock_retrieve):

    mock_retrieve.return_value = []

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["context_sufficient"] = True
    state["relevance_reason"] = "Previous decision"

    result = retrieval_node(state)

    assert result["context_sufficient"] is False
    assert result["relevance_reason"] == ""


@patch(f"{MODULE}.retrieve_documents")
def test_preserve_execution_trace(mock_retrieve):

    mock_retrieve.return_value = []

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["execution_trace"] = [
        "classify_intent"
    ]

    result = retrieval_node(state)

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve"
    ]

    assert state["execution_trace"] == [
        "classify_intent"
    ]
