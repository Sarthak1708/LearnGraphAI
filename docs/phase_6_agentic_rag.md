
# Phase 6 - LangGraph and Agentic RAG

## 1. Objective

Transform the existing advanced RAG pipeline into a
controlled, stateful Agentic RAG workflow using LangGraph.

The system supports intent classification, advanced
retrieval, context relevance assessment, query rewriting,
bounded corrective retrieval, grounded answer generation,
citation validation and safe abstention.

## 2. Technology Stack

- LangGraph: State management and conditional execution
- LangChain: Prompt templates and LLM integration
- Groq: LLM inference
- Pydantic: Structured output validation
- BGE-small-en-v1.5: Dense embeddings
- PostgreSQL and pgvector: Vector retrieval
- PostgreSQL full-text search: Keyword retrieval
- Reciprocal Rank Fusion: Hybrid result fusion
- MiniLM cross-encoder: Reranking
- Pytest: Automated testing

## 3. Supported Intents

- qa: Question answering and conceptual explanations
- notes: Study notes and summaries
- quiz: MCQs and practice questions
- unsupported: Requests outside the application scope

Notes and quiz intents currently reach generation
placeholders. Actual generation is scheduled for Phase 7.

## 4. Agent State

The shared LangGraph state maintains:

- Original user question
- Workspace ID
- Classified intent
- Current search query
- Retrieval mode
- Retrieved chunks
- Formatted context
- Source references
- Context sufficiency decision
- Relevance assessment reason
- Retry count and maximum retries
- Generated answer
- Execution status
- Retrieval and generation latency
- Answer generation token usage
- Execution trace

## 5. Workflow

1. Classify the user intent.
2. Terminate unsupported requests.
3. Retrieve documents using advanced retrieval.
4. Build source-grounded context.
5. Evaluate context sufficiency.
6. Generate a response if context is sufficient.
7. Rewrite the query if context is insufficient.
8. Perform one corrective retrieval attempt.
9. Reassess the newly retrieved context.
10. Abstain if sufficient context is still unavailable.
11. Validate generated citation identifiers.
12. Return the answer, sources and execution metrics.

## 6. Corrective Retrieval

The maximum number of corrective retries is one.

The original user question remains unchanged.

Only the search query is rewritten.

The rewritten query is generated using:

- Original user request
- Classified intent
- Previous search query
- Reason for insufficient context

The workflow performs at most two retrieval attempts
under the default retry configuration.

## 7. Answer Generation

The generation node consumes the context already
available in LangGraph state.

It does not perform redundant document retrieval.

The existing RAG prompt instructs the LLM to generate
answers using retrieved source information.

Citation identifiers are validated before returning
the generated answer.

## 8. Error Handling

The workflow handles:

- Intent classification errors
- Retrieval errors
- Relevance assessment errors
- Query rewriting errors
- Answer generation errors
- Invalid citations
- Unsupported requests
- Insufficient context

## 9. Automated Testing

| Subphase | New Tests | Cumulative Tests |
|----------|-----------|------------------|
| Before Phase 6 | - | 311 |
| 6.1 State management | 16 | 327 |
| 6.2 Intent and routing | 24 | 351 |
| 6.3 Retrieval and relevance | 20 | 371 |
| 6.4 Corrective retrieval | 32 | 403 |
| 6.5 Answer generation | 26 | 429 |

Total new automated tests: 118

Latest confirmed regression result:

429 passed in approximately 30 seconds.

External services are mocked in the new automated
agent tests to avoid unnecessary API usage.

## 10. Observed Live Performance

Phase 6.3 demonstration results:

| Request | Retrieval Time | Total Time |
|---------|----------------|------------|
| Prepare notes on overfitting | 3.8972s | 5.6745s |
| Book a flight for me | 0.0000s | 0.3026s |
| What is the capital of France? | 3.2378s | 4.3688s |

These measurements are individual observations from
the retrieval and relevance demonstration.

They do not represent average latency or complete
end-to-end answer generation performance.

Live corrective retrieval was also confirmed during
Phase 6.4.

Comprehensive evaluation is deferred to Phase 9.

## 11. Design Decisions

- Single LangGraph workflow instead of multiple agents.
- One corrective retrieval attempt.
- Reuse existing retrieval and generation components.
- Preserve the original user question.
- No external web search fallback.
- No persistent conversational graph memory.
- No additional trained models.
- CPU-compatible local retrieval models.
- Existing free-tier services.

## 12. Known Limitations

- Relevance assessment is LLM-based and can be incorrect.
- Query rewriting does not guarantee improved retrieval.
- Corrective retrieval replaces the previous context.
- Citation validation checks identifiers, not factual
  support for individual claims.
- Nonstandard citation brackets may cause validation
  failures.
- Token metrics currently cover final answer generation,
  not all LLM operations.
- Comprehensive retrieval and answer quality evaluation
  remains pending.
- Notes and quiz generation remain placeholders.

## 13. Architecture

See agentic_rag_architecture.md for the automatically
exported LangGraph workflow.

## 14. Next Phase

Phase 7 will implement:

- Source-grounded study notes generation
- Structured MCQ generation
- Deterministic quiz scoring
- Integration into the existing LangGraph workflow
