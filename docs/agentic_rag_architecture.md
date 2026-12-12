# LearnGraph AI - Agentic RAG Architecture

Automatically generated from the compiled LangGraph workflow.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify_intent(classify_intent)
	retrieve(retrieve)
	assess_relevance(assess_relevance)
	rewrite_query(rewrite_query)
	generate(generate)
	abstain(abstain)
	unsupported_handler(unsupported_handler)
	error_handler(error_handler)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify_intent;
	assess_relevance -.-> abstain;
	assess_relevance -. &nbsp;error&nbsp; .-> error_handler;
	assess_relevance -.-> generate;
	assess_relevance -. &nbsp;rewrite&nbsp; .-> rewrite_query;
	classify_intent -. &nbsp;error&nbsp; .-> error_handler;
	classify_intent -. &nbsp;notes&nbsp; .-> retrieve;
	classify_intent -. &nbsp;unsupported&nbsp; .-> unsupported_handler;
	retrieve -. &nbsp;assess&nbsp; .-> assess_relevance;
	retrieve -. &nbsp;error&nbsp; .-> error_handler;
	rewrite_query -.-> abstain;
	rewrite_query -. &nbsp;error&nbsp; .-> error_handler;
	rewrite_query -.-> retrieve;
	abstain --> __end__;
	error_handler --> __end__;
	generate --> __end__;
	unsupported_handler --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
