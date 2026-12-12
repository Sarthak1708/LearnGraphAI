
from types import SimpleNamespace

from unittest.mock import patch

import pytest

from app.agents.state import create_initial_state

from app.agents.graph import build_agent_graph

from app.agents.nodes.relevance_node import (
    RelevanceResult
)


@pytest.fixture
def services():

    with (
        patch(
            "app.agents.nodes.intent_node.classify_intent"
        ) as intent,

        patch(
            "app.agents.nodes.retrieval_node.retrieve_documents"
        ) as retrieve,

        patch(
            "app.agents.nodes.retrieval_node.build_context"
        ) as context,

        patch(
            "app.agents.nodes.relevance_node.assess_relevance"
        ) as relevance,

        patch(
            "app.agents.nodes.rewrite_node.rewrite_query"
        ) as rewrite,

        patch(
            "app.agents.nodes.generation_node.get_llm"
        ) as llm,

        patch(
            "app.agents.nodes.generation_node.RAG_PROMPT"
        ) as prompt
    ):

        # Mock intent classification

        intent.return_value = "qa"

        # Mock document retrieval

        retrieve.return_value = [
            {
                "text": (
                    "PCA reduces dimensionality."
                ),

                "metadata": {
                    "source": "ml.pdf",

                    "source_type": "pdf",

                    "page_number": 10
                }
            }
        ]

        # Mock context construction

        context.return_value = (
            "[S1] PCA reduces dimensionality.",

            [
                {
                    "source_id": "S1",

                    "source": "ml.pdf",

                    "source_type": "pdf",

                    "page_number": 10
                }
            ]
        )

        # Mock relevance assessment

        relevance.return_value = RelevanceResult(
            is_sufficient=True,

            reason="Retrieved context is sufficient."
        )

        # Mock query rewriting

        rewrite.return_value = (
            "PCA dimensionality reduction "
            "principal components"
        )

        # Mock final answer generation

        chain = prompt.__or__.return_value

        chain.invoke.return_value = SimpleNamespace(
            content=(
                "PCA reduces dimensionality. [S1]"
            ),

            usage_metadata={
                "input_tokens": 100,

                "output_tokens": 20,

                "total_tokens": 120
            }
        )

        yield {
            "intent": intent,

            "retrieve": retrieve,

            "context": context,

            "relevance": relevance,

            "rewrite": rewrite,

            "llm": llm,

            "prompt": prompt,

            "chain": chain
        }


def run_graph(
    question="What is PCA?"
):

    graph = build_agent_graph()

    initial_state = create_initial_state(
        question=question,

        workspace_id="workspace-1",

        retrieval_mode="advanced",

        top_k=5
    )

    return graph.invoke(
        initial_state
    )


# Test 1: Normal retrieval without correction

def test_normal_retrieval(services):

    result = run_graph()

    assert result["status"] == "success"

    assert result["intent"] == "qa"

    assert result["context_sufficient"] is True

    assert result["retry_count"] == 0

    assert result["answer"] == (
        "PCA reduces dimensionality. [S1]"
    )

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance",

        "generate_answer",

        "validate_citations"
    ]

    services["retrieve"].assert_called_once()

    services["relevance"].assert_called_once()

    services["rewrite"].assert_not_called()

    services["chain"].invoke.assert_called_once()


# Test 2: Successful corrective retrieval

def test_corrective_retrieval_success(services):

    services["relevance"].side_effect = [

        RelevanceResult(
            is_sufficient=False,

            reason="Initial context is insufficient."
        ),

        RelevanceResult(
            is_sufficient=True,

            reason="Improved context is sufficient."
        )
    ]

    result = run_graph()

    assert result["status"] == "success"

    assert result["retry_count"] == 1

    assert result["context_sufficient"] is True

    assert services["retrieve"].call_count == 2

    assert services["relevance"].call_count == 2

    services["rewrite"].assert_called_once()

    services["chain"].invoke.assert_called_once()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance",

        "rewrite_query",

        "retrieve",

        "assess_relevance",

        "generate_answer",

        "validate_citations"
    ]


# Test 3: Abstention after maximum retries

def test_abstention_after_max_retries(services):

    services["relevance"].return_value = (
        RelevanceResult(
            is_sufficient=False,

            reason="Context does not answer the question."
        )
    )

    result = run_graph(
        "What is the capital of France?"
    )

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["retry_count"] == 1

    assert result["context_sufficient"] is False

    assert services["retrieve"].call_count == 2

    assert services["relevance"].call_count == 2

    services["rewrite"].assert_called_once()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance",

        "rewrite_query",

        "retrieve",

        "assess_relevance",

        "abstain"
    ]


# Test 4: Unsupported user request

def test_unsupported_request(services):

    services["intent"].return_value = (
        "unsupported"
    )

    result = run_graph(
        "Book a flight for me"
    )

    assert result["status"] == "unsupported"

    assert result["intent"] == "unsupported"

    assert result["retry_count"] == 0

    services["retrieve"].assert_not_called()

    services["relevance"].assert_not_called()

    services["rewrite"].assert_not_called()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "unsupported_handler"
    ]


# Test 5: Intent classification failure

def test_intent_classification_error(services):

    services["intent"].side_effect = (
        RuntimeError(
            "Intent classification failed"
        )
    )

    result = run_graph()

    assert result["status"] == "intent_error"

    services["retrieve"].assert_not_called()

    services["relevance"].assert_not_called()

    services["rewrite"].assert_not_called()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent_failed",

        "error_handler"
    ]


# Test 6: Retrieval failure

def test_retrieval_error(services):

    services["retrieve"].side_effect = (
        RuntimeError(
            "Database retrieval failed"
        )
    )

    result = run_graph()

    assert result["status"] == "retrieval_error"

    assert result["context_sufficient"] is False

    services["relevance"].assert_not_called()

    services["rewrite"].assert_not_called()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve_failed",

        "error_handler"
    ]


# Test 7: Relevance assessment failure

def test_relevance_error(services):

    services["relevance"].side_effect = (
        RuntimeError(
            "Relevance assessment failed"
        )
    )

    result = run_graph()

    assert result["status"] == "relevance_error"

    services["retrieve"].assert_called_once()

    services["rewrite"].assert_not_called()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance_failed",

        "error_handler"
    ]


# Test 8: Query rewriting failure

def test_rewrite_error(services):

    services["relevance"].return_value = (
        RelevanceResult(
            is_sufficient=False,

            reason="Context is insufficient."
        )
    )

    services["rewrite"].side_effect = (
        RuntimeError(
            "Query rewriting failed"
        )
    )

    result = run_graph()

    assert result["status"] == "rewrite_error"

    services["retrieve"].assert_called_once()

    services["rewrite"].assert_called_once()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance",

        "rewrite_failed",

        "error_handler"
    ]


# Test 9: Rewritten query used for second retrieval

def test_rewritten_query_used(services):

    original_question = "What is PCA?"

    rewritten_query = (
        "PCA dimensionality reduction "
        "principal components"
    )

    services["rewrite"].return_value = (
        rewritten_query
    )

    services["relevance"].side_effect = [

        RelevanceResult(
            is_sufficient=False,

            reason="More information is required."
        ),

        RelevanceResult(
            is_sufficient=True,

            reason="Context is now sufficient."
        )
    ]

    result = run_graph(
        original_question
    )

    assert result["status"] == "success"

    assert result["retry_count"] == 1

    assert result["question"] == (
        original_question
    )

    assert result["search_query"] == (
        rewritten_query
    )

    retrieval_calls = (
        services["retrieve"].call_args_list
    )

    assert len(retrieval_calls) == 2

    assert retrieval_calls[0].kwargs["query"] == (
        original_question
    )

    assert retrieval_calls[1].kwargs["query"] == (
        rewritten_query
    )

    # Final generation must use the original request

    generation_inputs = (
        services["chain"].invoke.call_args.args[0]
    )

    assert generation_inputs["question"] == (
        original_question
    )


# Test 10: Empty retrieval results

def test_empty_retrieval_results(services):

    services["retrieve"].return_value = []

    result = run_graph()

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["context_sufficient"] is False

    assert result["retrieved_chunks"] == []

    assert result["retry_count"] == 1

    assert services["retrieve"].call_count == 2

    services["context"].assert_not_called()

    services["relevance"].assert_not_called()

    services["rewrite"].assert_called_once()

    services["chain"].invoke.assert_not_called()

    assert result["execution_trace"] == [
        "classify_intent",

        "retrieve",

        "assess_relevance",

        "rewrite_query",

        "retrieve",

        "assess_relevance",

        "abstain"
    ]
