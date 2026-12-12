
import re

from functools import lru_cache

from app.llm.llm_model import get_llm
from app.llm.prompts import QUIZ_PROMPT

from app.learning.quiz_schema import QuizResult


DEFAULT_QUESTION_COUNT = 5

MAX_QUESTION_COUNT = 10

QUIZ_MAX_TOKENS = 4096


class InvalidQuizCitationsError(ValueError):

    pass


# Extract requested number of questions

def extract_question_count(question: str) -> int:

    pattern = (
        r"\b(\d+)\s*"
        r"(?:mcqs?|questions?|multiple.choice questions?)\b"
    )

    match = re.search(
        pattern,
        question,
        flags=re.IGNORECASE
    )

    if not match:

        return DEFAULT_QUESTION_COUNT

    count = int(match.group(1))

    return max(
        1,
        min(count, MAX_QUESTION_COUNT)
    )


# Create and cache the quiz generation chain

@lru_cache(maxsize=1)
def get_quiz_chain():

    base_llm = get_llm()

    # Increase token limit only for quiz generation

    quiz_llm = base_llm.model_copy(
        update={
            "max_tokens": QUIZ_MAX_TOKENS
        }
    )

    structured_llm = quiz_llm.with_structured_output(
        QuizResult,
        method="json_mode",
        include_raw=True
    )

    chain = QUIZ_PROMPT | structured_llm

    return chain


# Validate citations against retrieved sources

def validate_quiz_sources(
    quiz: QuizResult,
    sources: list[dict]
) -> list[dict]:

    source_map = {
        source["source_id"]: source
        for source in sources
    }

    cited_sources = {}

    for question in quiz.questions:

        for source_id in question.source_ids:

            if source_id not in source_map:

                raise InvalidQuizCitationsError(
                    f"Unknown source identifier: {source_id}"
                )

            cited_sources[source_id] = (
                source_map[source_id]
            )

    return list(cited_sources.values())


# Main quiz generation function

def generate_quiz(
    question: str,
    context: str,
    sources: list[dict],
    num_questions: int = DEFAULT_QUESTION_COUNT
) -> dict:

    # Validate input

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if not context.strip():

        raise ValueError(
            "Context cannot be empty."
        )

    if not 1 <= num_questions <= MAX_QUESTION_COUNT:

        raise ValueError(
            "Question count must be between 1 and 10."
        )

    # Load the quiz generation chain

    chain = get_quiz_chain()

    # Generate structured quiz

    response = chain.invoke(
        {
            "question": question,
            "context": context,
            "num_questions": num_questions
        }
    )

    # Extract raw LLM response

    raw_response = response.get("raw")

    # Extract response metadata

    response_metadata = (
        getattr(
            raw_response,
            "response_metadata",
            None
        ) or {}
    )

    finish_reason = response_metadata.get(
        "finish_reason",
        "unknown"
    )

    # Extract token usage

    usage = (
        getattr(
            raw_response,
            "usage_metadata",
            None
        ) or {}
    )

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

    metrics = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens
    }

    # Validate structured output parsing

    parsing_error = response.get(
        "parsing_error"
    )

    if parsing_error is not None:

        raise ValueError(
            "The generated quiz could not be parsed. "
            f"Finish reason: {finish_reason}. "
            f"Output tokens: {output_tokens}. "
            f"Parsing error type: "
            f"{type(parsing_error).__name__}."
        ) from parsing_error

    # Extract parsed quiz

    quiz = response.get("parsed")

    if not isinstance(quiz, QuizResult):

        raise ValueError(
            "Invalid structured quiz response."
        )

    # Handle insufficient learning context

    if quiz.status == "insufficient_context":

        return {
            "status": "insufficient_context",
            "quiz": None,
            "sources": [],
            **metrics
        }

    # Validate exact question count

    actual_count = len(quiz.questions)

    if actual_count != num_questions:

        raise ValueError(
            "Generated question count mismatch. "
            f"Expected: {num_questions}, "
            f"Received: {actual_count}. "
            f"Finish reason: {finish_reason}. "
            f"Output tokens: {output_tokens}."
        )

    # Validate all question citations

    cited_sources = validate_quiz_sources(
        quiz,
        sources
    )

    # Return validated quiz

    return {
        "status": "success",
        "quiz": quiz.model_dump(),
        "sources": cited_sources,
        **metrics
    }
