
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.learning.quiz_schema import QuizResult

from app.learning.quiz_generator import (
    extract_question_count,
    generate_quiz,
    validate_quiz_sources,
    InvalidQuizCitationsError
)

from app.agents.state import create_initial_state

from app.agents.nodes.generation_node import (
    generation_node
)


MODULE = "app.learning.quiz_generator"

NODE_MODULE = "app.agents.nodes.generation_node"


def sample_sources():

    return [
        {
            "source_id": "S1",
            "source": "ml.pdf"
        },
        {
            "source_id": "S2",
            "source": "lecture.pptx"
        }
    ]


def sample_quiz():

    return QuizResult(
        status="success",
        title="PCA Quiz",
        questions=[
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
    )


@pytest.fixture
def mocked_chain():

    with patch(
        f"{MODULE}.get_quiz_chain"
    ) as get_chain:

        chain = get_chain.return_value

        chain.invoke.return_value = {
            "parsed": sample_quiz(),

            "parsing_error": None,

            "raw": SimpleNamespace(
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 80,
                    "total_tokens": 180
                }
            )
        }

        yield chain


def run_generator(num_questions=1):

    return generate_quiz(
        question="Generate 1 MCQ on PCA",
        context="[S1] PCA reduces dimensionality.",
        sources=sample_sources(),
        num_questions=num_questions
    )


# Test question count extraction

@pytest.mark.parametrize(
    "user_request, expected",
    [
        ("Generate 3 MCQs on PCA", 3),
        ("Generate 5 questions on PCA", 5),
        ("Generate MCQs on PCA", 5),
        ("Generate 20 MCQs on PCA", 10),
        ("Generate 0 MCQs on PCA", 1),
        ("Generate 1 MCQ on PCA", 1)
    ]
)
def test_question_count(user_request, expected):

    assert extract_question_count(
        user_request
    ) == expected


# Test successful quiz generation

def test_successful_generation(mocked_chain):

    result = run_generator()

    assert result["status"] == "success"

    assert len(
        result["quiz"]["questions"]
    ) == 1


# Test token usage tracking

def test_token_usage(mocked_chain):

    result = run_generator()

    assert result["input_tokens"] == 100

    assert result["output_tokens"] == 80

    assert result["total_tokens"] == 180


# Test that only cited sources are returned

def test_only_cited_sources_returned(mocked_chain):

    result = run_generator()

    assert len(result["sources"]) == 1

    assert (
        result["sources"][0]["source_id"]
        == "S1"
    )


# Test correct prompt inputs

def test_correct_prompt_inputs(mocked_chain):

    run_generator()

    mocked_chain.invoke.assert_called_once_with({
        "question": "Generate 1 MCQ on PCA",

        "context": (
            "[S1] PCA reduces dimensionality."
        ),

        "num_questions": 1
    })


# Test incorrect generated question count

def test_wrong_question_count(mocked_chain):

    with pytest.raises(ValueError):

        run_generator(num_questions=2)


# Test invalid source citations

def test_invalid_citations(mocked_chain):

    quiz = sample_quiz()

    quiz.questions[0].source_ids = ["S99"]

    mocked_chain.invoke.return_value[
        "parsed"
    ] = quiz

    with pytest.raises(
        InvalidQuizCitationsError
    ):

        run_generator()


# Test JSON parsing failure

def test_parsing_error(mocked_chain):

    mocked_chain.invoke.return_value[
        "parsing_error"
    ] = ValueError("Invalid JSON")

    with pytest.raises(ValueError):

        run_generator()


# Test missing structured output

def test_missing_parsed_output(mocked_chain):

    mocked_chain.invoke.return_value[
        "parsed"
    ] = None

    with pytest.raises(ValueError):

        run_generator()


# Test insufficient learning context

def test_insufficient_context(mocked_chain):

    mocked_chain.invoke.return_value[
        "parsed"
    ] = QuizResult(
        status="insufficient_context",
        title="",
        questions=[]
    )

    result = run_generator()

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["quiz"] is None

    assert result["sources"] == []


# Test invalid requested question counts

@pytest.mark.parametrize(
    "count",
    [0, 11]
)
def test_invalid_requested_count(
    mocked_chain,
    count
):

    with pytest.raises(ValueError):

        run_generator(num_questions=count)

    mocked_chain.invoke.assert_not_called()


# Test source identifier validation

def test_source_validation():

    sources = validate_quiz_sources(
        sample_quiz(),
        sample_sources()
    )

    assert len(sources) == 1

    assert sources[0]["source_id"] == "S1"


# Create sample LangGraph state

def sample_state():

    state = create_initial_state(
        "Generate 1 MCQ on PCA",
        "workspace-1"
    )

    state["intent"] = "quiz"

    state["context_sufficient"] = True

    state["context"] = (
        "[S1] PCA reduces dimensionality."
    )

    state["sources"] = sample_sources()

    return state


# Test successful quiz generation node

def test_quiz_generation_node():

    with patch(
        f"{NODE_MODULE}.generate_quiz"
    ) as generate:

        generate.return_value = {
            "status": "success",

            "quiz": sample_quiz().model_dump(),

            "sources": [sample_sources()[0]],

            "input_tokens": 100,

            "output_tokens": 80,

            "total_tokens": 180
        }

        result = generation_node(
            sample_state()
        )

        assert result["status"] == "success"

        assert result["quiz"] is not None

        assert result["total_tokens"] == 180

        assert result["execution_trace"] == [
            "generate_quiz",
            "validate_quiz"
        ]


# Test generation skipped for insufficient context

def test_quiz_node_insufficient_context():

    state = sample_state()

    state["context_sufficient"] = False

    with patch(
        f"{NODE_MODULE}.generate_quiz"
    ) as generate:

        result = generation_node(state)

        assert result["status"] == (
            "insufficient_context"
        )

        generate.assert_not_called()


# Test quiz generation failure

def test_quiz_node_generation_error():

    with patch(
        f"{NODE_MODULE}.generate_quiz",

        side_effect=RuntimeError("LLM error")
    ):

        result = generation_node(
            sample_state()
        )

        assert result["status"] == (
            "generation_error"
        )

        assert result["quiz"] is None


# Test quiz generation with invalid citations

def test_quiz_node_invalid_citations():

    with patch(
        f"{NODE_MODULE}.generate_quiz",

        side_effect=InvalidQuizCitationsError(
            "Unknown source"
        )
    ):

        result = generation_node(
            sample_state()
        )

        assert result["status"] == (
            "invalid_citations"
        )

        assert result["quiz"] is None
