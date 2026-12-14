
import streamlit as st


TRACE_LABELS = {
    "classify_intent": "Classify user intent",
    "retrieve": "Retrieve relevant chunks",
    "assess_relevance": "Assess context relevance",
    "rewrite_query": "Rewrite search query",
    "generate_answer": "Generate grounded response",
    "validate_citations": "Validate source citations",
    "generate_quiz": "Generate structured quiz",
    "validate_quiz": "Validate generated quiz",
    "generation_skipped": "Skip unsupported generation",
    "generation_abstained": "Abstain from answering",
    "citation_validation_failed": "Citation validation failed",
    "generation_failed": "Generation failed",
    "quiz_generation_failed": "Quiz generation failed",
    "abstain": "Insufficient source information",
    "unsupported_handler": "Handle unsupported request",
    "error_handler": "Handle execution error"
}


def render_agent_metrics(metrics):

    if not metrics:

        return

    with st.expander("📊 Agent performance"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Retrieval time",
            f"{metrics['retrieval_time']:.2f}s"
        )

        col2.metric(
            "Generation time",
            f"{metrics['generation_time']:.2f}s"
        )

        col3.metric(
            "Total time",
            f"{metrics['total_time']:.2f}s"
        )

        st.divider()

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Input tokens",
            metrics["input_tokens"]
        )

        col5.metric(
            "Output tokens",
            metrics["output_tokens"]
        )

        col6.metric(
            "Total tokens",
            metrics["total_tokens"]
        )

        st.divider()

        col7, col8 = st.columns(2)

        col7.metric(
            "Retrieved chunks",
            metrics["retrieved_chunks"]
        )

        col8.metric(
            "Corrective retries",
            metrics["retry_count"]
        )

        st.caption(
            "Token counts represent the final "
            "generation call, not every LLM call "
            "in the agent workflow."
        )


def render_execution_trace(
    execution_trace,
    search_query=None,
    retrieval_mode=None,
    context_sufficient=None,
    intent=None
):

    if not execution_trace:

        return

    with st.expander("🔍 Agent execution trace"):

        if intent:

            st.caption(
                f"Detected intent: {intent}"
            )

        if retrieval_mode:

            st.caption(
                f"Retrieval mode: {retrieval_mode}"
            )

        if search_query:

            st.text(
                f"Final search query: {search_query}"
            )

        if context_sufficient is not None:

            if context_sufficient:

                st.success("Context is sufficient.")

            else:

                st.warning("Context is insufficient.")

        st.divider()

        for index, step in enumerate(
            execution_trace,
            start=1
        ):

            label = TRACE_LABELS.get(
                step,
                step.replace("_", " ").capitalize()
            )

            st.text(
                f"{index}. {label}"
            )

            if index < len(execution_trace):

                st.caption("↓")
