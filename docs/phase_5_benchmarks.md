# LearnGraph AI — Phase 5 Benchmark Report

## Objective

Improve retrieval relevance through PostgreSQL full-text search, hybrid retrieval, Reciprocal Rank Fusion and cross-encoder reranking.

## Implemented Components

- PostgreSQL full-text search with GIN indexing.
- BGE-small semantic retrieval using pgvector.
- Reciprocal Rank Fusion with k = 60.
- MiniLM-L6-v2 cross-encoder reranking.
- Configurable dense, hybrid and advanced retrieval modes.
- Multi-source RAG integration.
- Retrieval evaluation metrics.

## Retrieval Configuration

| Parameter | Value |
|---|---|
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Dense candidates | 20 |
| Keyword candidates | Up to 20 |
| RRF constant | 60 |
| Fused candidates | Up to 20 |
| Final context chunks | Up to 5 |
| Reranking model | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Reranking batch size | 8 |
| Execution device | CPU |

## Evaluation Methodology

Eight development questions were selected across the available source collection. Candidate chunks from all three retrieval methods were pooled, deduplicated and manually labeled using binary relevance judgments.

All retrieval methods were evaluated using the same workspace and top-k configuration. Models were warmed up before latency measurement.

## Benchmark Results

| Metric | Dense | Hybrid | Advanced |
|---|---|---|---|
| Recall@5 | Pending | Pending | Pending |
| MRR@5 | Pending | Pending | Pending |
| NDCG@5 | Pending | Pending | Pending |
| Average retrieval latency | Pending | Pending | Pending |
| Manual answer evaluation | Pending | Pending | Pending |

## Automated Testing

- Previous regression suite: 293 passing tests.
- Additional evaluation metric tests: 18 planned.
- Final verified test count: Pending.

## Limitations

- Small development evaluation dataset.
- Relevance judgments are manually assigned by one evaluator.
- Pooled relevance judgments are not exhaustive corpus-level ground truth.
- Evaluation questions are not an independent held-out test set.
- Network latency may affect database retrieval measurements.
- Cross-encoder inference adds computational overhead.
- Citation validation does not guarantee claim-level factual correctness.
- Unjudged retrieved chunks require further review.

## Conclusion

To be completed after reviewing the actual benchmark results.