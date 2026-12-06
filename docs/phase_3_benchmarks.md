# LearnGraph AI — Phase 3 Baseline Benchmarks

## Configuration

- Hardware: Intel Core i7-1260P, 16 GB RAM, integrated graphics
- Python: 3.12.4
- Embedding model: BAAI/bge-small-en-v1.5
- Embedding dimensions: 384
- Vector database: Supabase PostgreSQL with pgvector
- LLM: GPT-OSS 120B via Groq
- Framework: LangChain
- Retrieval: Exact cosine similarity search
- Chunk size: 1,000 characters
- Chunk overlap: 150 characters
- Embedding batch size: 8
- Database upload batch size: 50
- Retrieval Top-K: 5
- Paid infrastructure expenditure: ₹0

## Dataset

- Document: PML_CME_Notes.pdf
- Extracted pages: 98
- Document chunks: 323
- Average embedding-token length: 285
- Maximum embedding-token length: 505

## Embedding and Retrieval Performance

| Metric | Result |
|---|---:|
| Embedding generation time | 52.12 seconds |
| Embedding throughput | 6.20 chunks/second |
| Embedding storage size | 484.5 KiB |
| Database ingestion time | 20.71 seconds |
| NumPy average retrieval latency | 34.26 ms |
| Supabase average retrieval latency | 1,182.64 ms |
| Standalone LLM response time | 1.3379 seconds |

## Basic RAG Performance

- Total invocations: 10
- Accepted answers: 4
- Citation validation failures: 3
- Expected abstentions: 3
- Preliminary behavioral pass rate: 70%
- In-domain citation acceptance: 4/7
- Expected abstention tests passed: 3/3
- Average end-to-end latency: approximately 2.19 seconds
- Fastest response: 1.4186 seconds
- Slowest response: 2.7294 seconds
- Total reported tokens: 20,177

## Observed Reliability Issues

1. The standalone LLM produced an incorrect cosine similarity calculation despite generating correct Python code.
2. Three RAG answers initially failed citation validation but passed during retesting.
3. The original rejected answers were not captured, so the precise citation failure cause remains unknown.
4. Dense retrieval sometimes ranked the most directly useful passage below other related passages.
5. Out-of-domain queries still retrieved unrelated chunks.
6. Citation validation verifies recognized source identifiers but does not establish claim-level factual grounding.

## Planned Improvements

- PostgreSQL full-text search
- Hybrid dense and keyword retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Enhanced citation validation
- LangGraph corrective generation and bounded retries
- Semantic grounding evaluation
- Deterministic numerical verification
- Document-level content hashing

## Benchmark Limitations

These measurements were collected using a small dataset and a limited number of queries. They are preliminary engineering benchmarks, not statistically robust evaluations.

Successful citation validation does not guarantee factual correctness. Latency varies with network conditions, provider load, prompt length and generation behavior.

Formal Recall@K, MRR, NDCG and faithfulness evaluations will be conducted in later phases.