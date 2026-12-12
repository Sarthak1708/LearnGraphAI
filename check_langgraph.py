
from langgraph.graph import (
    StateGraph,
    START,
    END
)

from app.agents.state import (
    AgentState,
    create_initial_state
)

def demo_intent_node(state: AgentState):

    print("Executing intent node...")

    return {
        "intent": "qa",

        "execution_trace": [
            *state["execution_trace"],
            "demo_intent"
        ]
    }

def demo_generation_node(state: AgentState):

    print("Executing generation node...")

    return {
        "answer": (
            f"LangGraph successfully processed: "
            f"{state['question']}"
        ),

        "status": "success",

        "execution_trace": [
            *state["execution_trace"],
            "demo_generation"
        ]
    }

def build_demo_graph():

    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node(
        "classify_intent",
        demo_intent_node
    )

    workflow.add_node(
        "generate_answer",
        demo_generation_node
    )

    # Connect nodes
    workflow.add_edge(
        START,
        "classify_intent"
    )

    workflow.add_edge(
        "classify_intent",
        "generate_answer"
    )

    workflow.add_edge(
        "generate_answer",
        END
    )

    return workflow.compile()

def main():

    graph = build_demo_graph()

    initial_state = create_initial_state(
        question="What is gradient descent?",
        workspace_id="demo-workspace"
    )

    print("\nINITIAL STATE")
    print("=" * 50)

    print("Question:", initial_state["question"])
    print("Intent:", initial_state["intent"])
    print("Status:", initial_state["status"])

    print("\nEXECUTING GRAPH")
    print("=" * 50)

    result = graph.invoke(initial_state)

    print("\nFINAL STATE")
    print("=" * 50)

    print("Question:", result["question"])
    print("Intent:", result["intent"])
    print("Answer:", result["answer"])
    print("Status:", result["status"])
    print("Execution trace:", result["execution_trace"])

    print("\nGRAPH STRUCTURE")
    print("=" * 50)

    print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    main()