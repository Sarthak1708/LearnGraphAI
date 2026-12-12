
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState

from app.agents.nodes.intent_node import intent_node
from app.agents.nodes.retrieval_node import retrieval_node
from app.agents.nodes.relevance_node import relevance_node
from app.agents.nodes.rewrite_node import rewrite_node

from app.agents.nodes.generation_node import generation_node

from app.agents.routing import (
    route_intent,
    route_after_retrieval,
    route_after_relevance,
    route_after_rewrite
)


def unsupported_handler(state: AgentState) -> dict:

    return {
        "status": "unsupported",

        "answer": (
            "This request is outside the scope "
            "of LearnGraph AI."
        ),

        "execution_trace": [
            *state["execution_trace"],
            "unsupported_handler"
        ]
    }


def error_handler(state: AgentState) -> dict:

    return {
        "answer": state["answer"] or (
            "Unable to process your request. "
            "Please try again."
        ),

        "execution_trace": [
            *state["execution_trace"],
            "error_handler"
        ]
    }


def abstain_node(state: AgentState) -> dict:

    return {
        "status": "insufficient_context",

        "answer": (
            "I could not find sufficient information "
            "in the uploaded sources to fulfil "
            "your request."
        ),

        "execution_trace": [
            *state["execution_trace"],
            "abstain"
        ]
    }




def build_agent_graph():

    workflow = StateGraph(AgentState)

    # Register nodes

    workflow.add_node(
        "classify_intent",
        intent_node
    )

    workflow.add_node(
        "retrieve",
        retrieval_node
    )

    workflow.add_node(
        "assess_relevance",
        relevance_node
    )

    workflow.add_node(
        "rewrite_query",
        rewrite_node
    )

    workflow.add_node(
        "generate",
        generation_node
    )

    workflow.add_node(
        "abstain",
        abstain_node
    )

    workflow.add_node(
        "unsupported_handler",
        unsupported_handler
    )

    workflow.add_node(
        "error_handler",
        error_handler
    )

    # Entry point

    workflow.add_edge(
        START,
        "classify_intent"
    )

    # Intent routing

    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "qa": "retrieve",
            "notes": "retrieve",
            "quiz": "retrieve",
            "unsupported": "unsupported_handler",
            "error": "error_handler"
        }
    )

    # Retrieval routing

    workflow.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "assess": "assess_relevance",
            "error": "error_handler"
        }
    )

    # Relevance routing

    workflow.add_conditional_edges(
        "assess_relevance",
        route_after_relevance,
        {
            "generate": "generate",
            "rewrite": "rewrite_query",
            "abstain": "abstain",
            "error": "error_handler"
        }
    )

    # Corrective retrieval loop

    workflow.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "retrieve": "retrieve",
            "abstain": "abstain",
            "error": "error_handler"
        }
    )

    # Terminal nodes

    workflow.add_edge("generate", END)
    workflow.add_edge("abstain", END)
    workflow.add_edge("unsupported_handler", END)
    workflow.add_edge("error_handler", END)

    return workflow.compile()
