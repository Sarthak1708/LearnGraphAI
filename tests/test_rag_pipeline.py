import pytest

from unittest.mock import Mock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.rag import rag_pipeline


@pytest.fixture
def mock_retrieval(monkeypatch):

    results = [
        {
            "text": "PCA reduces dimensionality.",
            "metadata": {
                "source": "ml_notes.pdf",
                "page_number": 14,
                "chunk_id": "chunk-1"
            },
            "similarity_score": 0.85
        }
    ]

    retrieval = Mock(return_value=results)

    monkeypatch.setattr(
        rag_pipeline,
        "database_vector_search",
        retrieval
    )

    return retrieval


@pytest.fixture
def mock_llm(monkeypatch):

    def configure(answer):

        response = AIMessage(
            content=answer,
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120
            }
        )

        invoke = Mock(return_value=response)

        fake_llm = RunnableLambda(invoke)

        monkeypatch.setattr(
            rag_pipeline,
            "get_llm",
            lambda: fake_llm
        )

        return invoke

    return configure


def test_successful_rag_answer(
    mock_retrieval,
    mock_llm
):

    mock_llm("PCA reduces dimensions [S1].")

    result = rag_pipeline.generate_rag_answer(
        "What is PCA?",
        "test-workspace"
    )

    assert result["status"] == "success"

    assert "[S1]" in result["answer"]

    assert result["sources"][0]["page_number"] == 14

    mock_retrieval.assert_called_once_with(
        query="What is PCA?",
        workspace_id="test-workspace",
        top_k=5
    )


def test_insufficient_context(
    mock_retrieval,
    mock_llm
):

    mock_llm("INSUFFICIENT_CONTEXT")

    result = rag_pipeline.generate_rag_answer(
        "What is the capital of France?",
        "test-workspace"
    )

    assert result["status"] == "insufficient_context"

    assert result["sources"] == []


def test_invalid_citations(
    mock_retrieval,
    mock_llm
):

    mock_llm("PCA reduces dimensions [S9].")

    result = rag_pipeline.generate_rag_answer(
        "What is PCA?",
        "test-workspace"
    )

    assert result["status"] == "invalid_citations"

    assert result["sources"] == []


def test_missing_citations(
    mock_retrieval,
    mock_llm
):

    mock_llm("PCA reduces dimensions.")

    result = rag_pipeline.generate_rag_answer(
        "What is PCA?",
        "test-workspace"
    )

    assert result["status"] == "invalid_citations"


def test_empty_retrieval(
    mock_retrieval,
    mock_llm
):

    mock_retrieval.return_value = []

    invoke = mock_llm("Unexpected answer")

    result = rag_pipeline.generate_rag_answer(
        "What is PCA?",
        "test-workspace"
    )

    assert result["status"] == "insufficient_context"

    assert result["retrieved_chunks"] == 0

    assert result["total_tokens"] == 0

    invoke.assert_not_called()


def test_empty_question():

    with pytest.raises(ValueError):

        rag_pipeline.generate_rag_answer(
            "   ",
            "test-workspace"
        )


def test_performance_metadata(
    mock_retrieval,
    mock_llm
):

    mock_llm("PCA reduces dimensions [S1].")

    result = rag_pipeline.generate_rag_answer(
        "What is PCA?",
        "test-workspace"
    )

    assert result["input_tokens"] == 100

    assert result["output_tokens"] == 20

    assert result["total_tokens"] == 120

    assert result["retrieval_time"] >= 0

    assert result["generation_time"] >= 0

    assert result["total_time"] >= 0


from unittest.mock import patch

import pytest


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "advanced"]
)
def test_rag_retrieval_mode_routing(mode):

    from app.rag.rag_pipeline import generate_rag_answer

    with patch(
        "app.rag.rag_pipeline.retrieve_documents"
    ) as mock_retrieve:

        mock_retrieve.return_value = []

        response = generate_rag_answer(
            question="What is PCA?",
            workspace_id="workspace-1",
            retrieval_mode=mode
        )

        mock_retrieve.assert_called_once_with(
            query="What is PCA?",
            workspace_id="workspace-1",
            top_k=5,
            mode=mode
        )

        assert response["retrieval_mode"] == mode

        assert response["status"] == (
            "insufficient_context"
        )


def test_rag_invalid_retrieval_mode():

    from app.rag.rag_pipeline import generate_rag_answer

    with pytest.raises(ValueError):

        generate_rag_answer(
            question="What is PCA?",
            workspace_id="workspace-1",
            retrieval_mode="unknown"
        )
