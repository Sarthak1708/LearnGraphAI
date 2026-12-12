
from time import perf_counter

from langgraph.graph import StateGraph, START, END

from app.agents.state import (
    AgentState,
    create_initial_state
)

from app.agents.nodes.intent_node import intent_node
from app.agents.routing import route_intent


def qa_handler(state: AgentState):

    return {
        "answer": "Question answering route selected.",
        "status": "routed",

        "execution_trace": [
            *state["execution_trace"],
            "qa_handler"
        ]
    }


def notes_handler(state: AgentState):

    return {
        "answer": "Notes generation route selected.",
        "status": "routed",

        "execution_trace": [
            *state["execution_trace"],
            "notes_handler"
        ]
    }


def quiz_handler(state: AgentState):

    return {
        "answer": "Quiz generation route selected.",
        "status": "routed",

        "execution_trace": [
            *state["execution_trace"],
            "quiz_handler"
        ]
    }


def unsupported_handler(state: AgentState):

    return {
        "answer": (
            "This request is outside the scope "
            "of LearnGraph AI."
        ),

        "status": "unsupported",

        "execution_trace": [
            *state["execution_trace"],
            "unsupported_handler"
        ]
    }


def error_handler(state: AgentState):

    return {
        "status": "intent_error",

        "answer": (
            state["answer"]
            or "Unable to determine your request."
        ),

        "execution_trace": [
            *state["execution_trace"],
            "error_handler"
        ]
    }


def build_intent_graph():

    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent", intent_node)

    workflow.add_node("qa_handler", qa_handler)
    workflow.add_node("notes_handler", notes_handler)
    workflow.add_node("quiz_handler", quiz_handler)

    workflow.add_node(
        "unsupported_handler",
        unsupported_handler
    )

    workflow.add_node("error_handler", error_handler)

    workflow.add_edge(START, "classify_intent")

    workflow.add_conditional_edges(
        "classify_intent",
        route_intent,
        {
            "qa": "qa_handler",
            "notes": "notes_handler",
            "quiz": "quiz_handler",
            "unsupported": "unsupported_handler",
            "error": "error_handler"
        }
    )

    workflow.add_edge("qa_handler", END)
    workflow.add_edge("notes_handler", END)
    workflow.add_edge("quiz_handler", END)
    workflow.add_edge("unsupported_handler", END)
    workflow.add_edge("error_handler", END)

    return workflow.compile()


def main():

    graph = build_intent_graph()

    print("=" * 60)
    print("LEARNGRAPH AI - INTENT CLASSIFICATION")
    print("=" * 60)

    print("\nEnter a request or type 'exit'.")

    while True:

        question = input("\nEnter request: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        state = create_initial_state(
            question=question,
            workspace_id="demo-workspace"
        )

        start = perf_counter()

        result = graph.invoke(state)

        elapsed = perf_counter() - start

        print("\n" + "-" * 60)

        print("Request:", result["question"])
        print("Intent:", result["intent"])
        print("Status:", result["status"])
        print("Response:", result["answer"])

        print(
            "Execution trace:",
            result["execution_trace"]
        )

        print(f"Execution time: {elapsed:.4f}s")

        print("-" * 60)


if __name__ == "__main__":
    main()
