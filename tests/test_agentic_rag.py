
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
            "app.agents.nodes.generation_node.RAG_PROMPT"
        ) as prompt,

        patch(
            "app.agents.nodes.generation_node.get_llm"
        ) as llm
    ):

        intent.return_value = "qa"

        retrieve.return_value = [
            {"text": "PCA reduces dimensionality."}
        ]

        context.return_value = (
            "[S1] PCA reduces dimensionality.",
            [
                {
                    "source_id": "S1",
                    "source": "ml.pdf"
                }
            ]
        )

        relevance.return_value = RelevanceResult(
            is_sufficient=True,
            reason="Sufficient information."
        )

        rewrite.return_value = (
            "Principal component analysis"
        )

        chain = prompt.__or__.return_value

        chain.invoke.return_value = SimpleNamespace(
            content="PCA reduces dimensionality. [S1]",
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
            "chain": chain
        }


def run_graph():

    graph = build_agent_graph()

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    return graph.invoke(state)


def test_end_to_end_qa(services):

    result = run_graph()

    assert result["status"] == "success"

    assert result["answer"] == (
        "PCA reduces dimensionality. [S1]"
    )

    assert result["retry_count"] == 0

    assert result["total_tokens"] == 120

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve",
        "assess_relevance",
        "generate_answer",
        "validate_citations"
    ]


def test_no_redundant_retrieval(services):

    run_graph()

    services["retrieve"].assert_called_once()

    services["chain"].invoke.assert_called_once()


def test_generation_after_corrective_retrieval(
    services
):

    services["relevance"].side_effect = [
        RelevanceResult(
            is_sufficient=False,
            reason="Missing information"
        ),
        RelevanceResult(
            is_sufficient=True,
            reason="Information found"
        )
    ]

    services["context"].side_effect = [
        (
            "Initial insufficient context",
            [{"source_id": "S1"}]
        ),
        (
            "[S1] Corrected PCA context",
            [{"source_id": "S1"}]
        )
    ]

    result = run_graph()

    assert result["status"] == "success"

    assert result["retry_count"] == 1

    assert services["retrieve"].call_count == 2

    services["chain"].invoke.assert_called_once_with({
        "context": "[S1] Corrected PCA context",
        "question": "What is PCA?"
    })


def test_abstention_skips_generation(services):

    services["relevance"].return_value = (
        RelevanceResult(
            is_sufficient=False,
            reason="Information unavailable"
        )
    )

    result = run_graph()

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["retry_count"] == 1

    services["chain"].invoke.assert_not_called()


def test_unsupported_skips_generation(services):

    services["intent"].return_value = (
        "unsupported"
    )

    result = run_graph()

    assert result["status"] == "unsupported"

    services["retrieve"].assert_not_called()

    services["chain"].invoke.assert_not_called()


def test_invalid_citation_end_to_end(services):

    services["chain"].invoke.return_value.content = (
        "PCA reduces dimensionality. [S9]"
    )

    result = run_graph()

    assert result["status"] == "invalid_citations"

    assert result["sources"] == []


def test_generation_failure_end_to_end(services):

    services["chain"].invoke.side_effect = (
        RuntimeError("Generation failed")
    )

    result = run_graph()

    assert result["status"] == "generation_error"

    assert result["execution_trace"][-1] == (
        "generation_failed"
    )



def test_quiz_end_to_end(services):

    services["intent"].return_value = "quiz"

    with patch(
        "app.agents.nodes.generation_node.generate_quiz"
    ) as generate:

        generate.return_value = {
            "status": "success",

            "quiz": {
                "status": "success",

                "title": "PCA Quiz",

                "questions": [
                    {
                        "question": "What is PCA used for?",

                        "options": [
                            "Classification",
                            "Dimensionality reduction",
                            "Data augmentation",
                            "Hyperparameter tuning"
                        ],

                        "correct_answer": 1,

                        "explanation": (
                            "PCA reduces dimensionality."
                        ),

                        "source_ids": ["S1"]
                    }
                ]
            },

            "sources": [
                {
                    "source_id": "S1",
                    "source": "ml.pdf"
                }
            ],

            "input_tokens": 100,

            "output_tokens": 80,

            "total_tokens": 180
        }

        result = run_graph()

        assert result["status"] == "success"

        assert result["intent"] == "quiz"

        assert result["quiz"] is not None

        assert result["quiz"]["title"] == "PCA Quiz"

        assert result["total_tokens"] == 180

        assert result["execution_trace"] == [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_quiz",
            "validate_quiz"
        ]

        generate.assert_called_once()

        services["chain"].invoke.assert_not_called()

def test_quiz_end_to_end(services):

    services["intent"].return_value = "quiz"

    with patch(
        "app.agents.nodes.generation_node.generate_quiz"
    ) as generate:

        generate.return_value = {
            "status": "success",

            "quiz": {
                "status": "success",

                "title": "PCA Quiz",

                "questions": [
                    {
                        "question": "What is PCA used for?",

                        "options": [
                            "Classification",
                            "Dimensionality reduction",
                            "Data augmentation",
                            "Hyperparameter tuning"
                        ],

                        "correct_answer": 1,

                        "explanation": (
                            "PCA reduces dimensionality."
                        ),

                        "source_ids": ["S1"]
                    }
                ]
            },

            "sources": [],

            "input_tokens": 100,

            "output_tokens": 80,

            "total_tokens": 180
        }

        result = run_graph()

        assert result["status"] == "success"

        assert result["intent"] == "quiz"

        assert result["quiz"] is not None

        assert result["execution_trace"] == [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_quiz",
            "validate_quiz"
        ]

        generate.assert_called_once()

        services["chain"].invoke.assert_not_called()