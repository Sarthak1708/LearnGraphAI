
from pathlib import Path

from app.agents.graph import build_agent_graph


def main():

    graph = build_agent_graph()

    mermaid = graph.get_graph().draw_mermaid()

    output_path = Path(
        "docs/agentic_rag_architecture.md"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    content = (
        "# LearnGraph AI - Agentic RAG Architecture\n\n"
        "Automatically generated from the compiled "
        "LangGraph workflow.\n\n"
        f"```mermaid\n{mermaid}\n```\n"
    )

    output_path.write_text(
        content,
        encoding="utf-8"
    )

    print("Graph exported successfully.")

    print("Saved to:", output_path)

    print("\nMERMAID GRAPH\n")

    print(mermaid)


if __name__ == "__main__":
    main()
