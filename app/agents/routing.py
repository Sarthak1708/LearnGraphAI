
from typing import Literal

from app.agents.state import AgentState


IntentRoute = Literal[
    "qa",
    "notes",
    "quiz",
    "unsupported",
    "error"
]


def route_intent(state: AgentState) -> IntentRoute:

    if state["status"] == "intent_error":
        return "error"

    intent = state["intent"]

    if intent == "qa":
        return "qa"

    if intent == "notes":
        return "notes"

    if intent == "quiz":
        return "quiz"

    if intent == "unsupported":
        return "unsupported"

    return "error"


def route_after_retrieval(state: AgentState) -> str:

    if state["status"] == "retrieval_error":

        return "error"

    return "assess"


def route_after_relevance(state: AgentState) -> str:

    if state["status"] in {
        "retrieval_error",
        "relevance_error"
    }:

        return "error"

    if state["context_sufficient"]:

        return "generate"

    if state["retry_count"] < state["max_retries"]:

        return "rewrite"

    return "abstain"


def route_after_rewrite(state: AgentState) -> str:

    if state["status"] == "rewrite_error":

        return "error"

    if state["status"] == "insufficient_context":

        return "abstain"

    return "retrieve"
