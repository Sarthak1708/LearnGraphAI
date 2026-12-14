import logging
from time import perf_counter

from app.agents.state import AgentState
from app.llm.llm_model import get_llm

from app.llm.prompts import (
    RAG_PROMPT,
    NOTES_PROMPT
)

from app.rag.citation_handler import (
    validate_citations,
    normalize_citations
)

from app.learning.quiz_generator import (
    generate_quiz,
    extract_question_count,
    InvalidQuizCitationsError
)


logger = logging.getLogger(__name__)


INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find sufficient information "
    "in the uploaded sources to fulfil your request."
)


def generate_quiz_response(
    state: AgentState
) -> dict:

    start = perf_counter()

    try:

        # Extract requested number of questions
        num_questions = extract_question_count(
            state["question"]
        )

        # Generate structured quiz
        result = generate_quiz(
            question=state["question"],
            context=state["context"],
            sources=state["sources"],
            num_questions=num_questions
        )

        # Track performance and token usage
        metrics = {
            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "input_tokens": (
                state["input_tokens"]
                + result["input_tokens"]
            ),

            "output_tokens": (
                state["output_tokens"]
                + result["output_tokens"]
            ),

            "total_tokens": (
                state["total_tokens"]
                + result["total_tokens"]
            )
        }

        # Handle insufficient context
        if result["status"] == "insufficient_context":

            return {
                **metrics,

                "status": "insufficient_context",

                "answer": INSUFFICIENT_CONTEXT_MESSAGE,

                "quiz": None,

                "sources": [],

                "execution_trace": [
                    *state["execution_trace"],
                    "generate_quiz",
                    "generation_abstained"
                ]
            }

        # Successful quiz generation
        return {
            **metrics,

            "status": "success",

            "answer": (
                f"Successfully generated "
                f"{num_questions} MCQs."
            ),

            "quiz": result["quiz"],

            "sources": result["sources"],

            "execution_trace": [
                *state["execution_trace"],
                "generate_quiz",
                "validate_quiz"
            ]
        }

    # Handle invalid source references
    except InvalidQuizCitationsError:

        return {
            "status": "invalid_citations",

            "answer": (
                "The generated quiz contains "
                "unverified source references."
            ),

            "quiz": None,

            "sources": [],

            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "execution_trace": [
                *state["execution_trace"],
                "generate_quiz",
                "citation_validation_failed"
            ]
        }

    # Handle quiz generation errors
    except Exception as e:

        logger.error(
            "Quiz generation failed: %s",
            type(e).__name__
        )

        return {
            "status": "generation_error",

            "answer": (
                "Unable to generate a valid quiz. "
                "Please try again."
            ),

            "quiz": None,

            "sources": [],

            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "execution_trace": [
                *state["execution_trace"],
                "quiz_generation_failed"
            ]
        }


def generation_node(state: AgentState) -> dict:

    # Validate available context
    if (
        not state["context_sufficient"]
        or not state["context"].strip()
    ):

        return {
            "status": "insufficient_context",

            "answer": INSUFFICIENT_CONTEXT_MESSAGE,

            "sources": [],

            "execution_trace": [
                *state["execution_trace"],
                "generation_skipped"
            ]
        }

    # Handle quiz generation separately
    if state["intent"] == "quiz":

        return generate_quiz_response(state)

    # Handle Q&A and notes generation
    start = perf_counter()

    try:

        llm = get_llm()

        # Select prompt based on intent
        if state["intent"] == "notes":

            prompt = NOTES_PROMPT

        else:

            prompt = RAG_PROMPT

        chain = prompt | llm

        # Generate response using retrieved context
        response = chain.invoke({
            "context": state["context"],
            "question": state["question"]
        })

        # Normalize citation formatting
        answer = normalize_citations(
            str(response.content).strip()
        )

        # Extract token usage
        usage = response.usage_metadata or {}

        input_tokens = usage.get(
            "input_tokens",
            0
        )

        output_tokens = usage.get(
            "output_tokens",
            0
        )

        total_tokens = usage.get(
            "total_tokens",
            input_tokens + output_tokens
        )

        # Track performance metrics
        metrics = {
            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "input_tokens": (
                state["input_tokens"]
                + input_tokens
            ),

            "output_tokens": (
                state["output_tokens"]
                + output_tokens
            ),

            "total_tokens": (
                state["total_tokens"]
                + total_tokens
            )
        }

        # Handle insufficient information
        if (
            not answer
            or answer == "INSUFFICIENT_CONTEXT"
        ):

            return {
                **metrics,

                "status": "insufficient_context",

                "answer": INSUFFICIENT_CONTEXT_MESSAGE,

                "sources": [],

                "execution_trace": [
                    *state["execution_trace"],
                    "generate_answer",
                    "generation_abstained"
                ]
            }

        # Validate citations
        citation_result = validate_citations(
            answer,
            state["sources"]
        )

        if not citation_result["is_valid"]:

            return {
                **metrics,

                "status": "invalid_citations",

                "answer": (
                    "The generated answer could not "
                    "be verified against the retrieved "
                    "source references."
                ),

                "sources": [],

                "execution_trace": [
                    *state["execution_trace"],
                    "generate_answer",
                    "citation_validation_failed"
                ]
            }

        # Successful answer or notes generation
        return {
            **metrics,

            "status": "success",

            "answer": answer,

            "sources": citation_result["cited_sources"],

            "execution_trace": [
                *state["execution_trace"],
                "generate_answer",
                "validate_citations"
            ]
        }

    # Handle answer generation errors
    except Exception as e:

        logger.error(
            "Answer generation failed: %s",
            type(e).__name__
        )

        return {
            "status": "generation_error",

            "answer": (
                "Unable to generate an answer. "
                "Please try again."
            ),

            "sources": [],

            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "execution_trace": [
                *state["execution_trace"],
                "generation_failed"
            ]
        }