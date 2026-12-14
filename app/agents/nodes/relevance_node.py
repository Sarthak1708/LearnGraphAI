import logging
from functools import lru_cache

from pydantic import BaseModel, Field

from app.agents.state import AgentState
from app.llm.llm_model import get_llm
from app.llm.prompts import RELEVANCE_PROMPT


logger = logging.getLogger(__name__)


class RelevanceResult(BaseModel):

    is_sufficient: bool = Field(
        description=(
            "Whether the retrieved context contains "
            "sufficient information for the request"
        ),
        strict=True
    )

    reason: str = Field(
        description="Short explanation of the decision",
        min_length=1
    )


@lru_cache(maxsize=1)
def get_relevance_chain():

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        RelevanceResult,
        method="json_mode"
    )

    return RELEVANCE_PROMPT | structured_llm


def assess_relevance(
    question: str,
    context: str,
    intent: str
) -> RelevanceResult:

    if not context.strip():

        return RelevanceResult(
            is_sufficient=False,
            reason="No context was retrieved."
        )

    chain = get_relevance_chain()

    result = chain.invoke({
        "question": question,
        "context": context,
        "intent": intent
    })

    return result


def relevance_node(state: AgentState) -> dict:

    if (
        not state["retrieved_chunks"]
        or not state["context"].strip()
    ):

        return {
            "context_sufficient": False,

            "relevance_reason": (
                "No context was retrieved."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "assess_relevance"
            ]
        }

    try:

        result = assess_relevance(
            question=state["question"],
            context=state["context"],
            intent=state["intent"] or "qa"
        )

    except Exception as e:

        logger.error(
            "Relevance assessment failed: %s",
            type(e).__name__
        )

        return {
            "context_sufficient": False,

            "relevance_reason": (
                "Context evaluation failed."
            ),

            "status": "relevance_error",

            "answer": (
                "Unable to evaluate the retrieved "
                "information. Please try again."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "assess_relevance_failed"
            ]
        }

    return {
        "context_sufficient": result.is_sufficient,

        "relevance_reason": result.reason,

        "execution_trace": [
            *state["execution_trace"],
            "assess_relevance"
        ]
    }