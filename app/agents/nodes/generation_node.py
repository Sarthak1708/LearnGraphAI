
from time import perf_counter

from app.agents.state import AgentState

from app.llm.llm_model import get_llm
from app.llm.prompts import RAG_PROMPT

from app.rag.citation_handler import validate_citations


INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find sufficient information "
    "in the uploaded sources to fulfil your request."
)


def generation_node(state: AgentState) -> dict:

    # Defensive context validation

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

    # Notes and quizzes will be implemented in Phase 7

    if state["intent"] in {"notes", "quiz"}:

        return {
            "status": "ready_for_generation",

            "answer": (
                "Sufficient context is available. "
                "Ready for response generation."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "ready_for_generation"
            ]
        }

    start = perf_counter()

    try:

        llm = get_llm()

        chain = RAG_PROMPT | llm

        response = chain.invoke({
            "context": state["context"],
            "question": state["question"]
        })

        answer = str(response.content).strip()

        usage = response.usage_metadata or {}

        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)

        total_tokens = usage.get(
            "total_tokens",
            input_tokens + output_tokens
        )

        metrics = {
            "generation_time": (
                state["generation_time"]
                + perf_counter() - start
            ),

            "input_tokens": (
                state["input_tokens"] + input_tokens
            ),

            "output_tokens": (
                state["output_tokens"] + output_tokens
            ),

            "total_tokens": (
                state["total_tokens"] + total_tokens
            )
        }

        # Handle insufficient information

        if not answer or answer == "INSUFFICIENT_CONTEXT":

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

        # Successful answer generation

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

    except Exception as e:

        print("\nANSWER GENERATION ERROR")
        print("Error type:", type(e).__name__)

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
