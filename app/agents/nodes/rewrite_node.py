import logging
from functools import lru_cache

from pydantic import BaseModel, Field

from app.agents.state import AgentState
from app.llm.llm_model import get_llm
from app.llm.prompts import QUERY_REWRITE_PROMPT


logger = logging.getLogger(__name__)


class RewriteResult(BaseModel):

    rewritten_query: str = Field(
        min_length=1,
        max_length=500,
        description="Improved search query"
    )


@lru_cache(maxsize=1)
def get_rewrite_chain():

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        RewriteResult,
        method="json_mode"
    )

    return QUERY_REWRITE_PROMPT | structured_llm


def rewrite_query(
    question: str,
    search_query: str,
    relevance_reason: str,
    intent: str
) -> str:

    chain = get_rewrite_chain()

    result = chain.invoke({
        "question": question,
        "search_query": search_query,
        "relevance_reason": relevance_reason,
        "intent": intent
    })

    rewritten_query = result.rewritten_query.strip()

    if not rewritten_query:

        raise ValueError(
            "Rewritten query cannot be empty."
        )

    return rewritten_query


def rewrite_node(state: AgentState) -> dict:

    # Prevent excessive corrective retrieval attempts
    if state["retry_count"] >= state["max_retries"]:

        return {
            "status": "insufficient_context",

            "answer": (
                "The maximum corrective retrieval "
                "attempts have been reached."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "rewrite_skipped"
            ]
        }

    try:

        improved_query = rewrite_query(
            question=state["question"],
            search_query=state["search_query"],
            relevance_reason=state["relevance_reason"],
            intent=state["intent"] or "qa"
        )

    except Exception as e:

        logger.error(
            "Query rewriting failed: %s",
            type(e).__name__
        )

        return {
            "status": "rewrite_error",

            "answer": (
                "Unable to improve the search query. "
                "Please try again."
            ),

            "execution_trace": [
                *state["execution_trace"],
                "rewrite_failed"
            ]
        }

    return {
        "search_query": improved_query,

        "retry_count": state["retry_count"] + 1,

        "context_sufficient": False,

        "status": "pending",

        "execution_trace": [
            *state["execution_trace"],
            "rewrite_query"
        ]
    }