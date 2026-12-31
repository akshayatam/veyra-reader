### Qwen3 4B Repeated Latency Benchmark

**Hardware:** Apple M1 Pro, 32 GB unified memory  
**Runtime:** Ollama, local inference  
**Model:** qwen3:4b  
**Evaluation:** 7 questions × 3 repetitions  
**Total requests:** 21

| Metric | Value |
|---|---:|
| Mean latency | 1,046.28 ms |
| Median latency | 1,036.31 ms |
| P95 latency | 1,269.28 ms |
| Minimum latency | 858.89 ms |
| Maximum latency | 1,275.36 ms |

The benchmark measures non-streaming Q&A latency
using a small synthetic document.

Limitations:
- Small evaluation fixture
- No streaming or first-token latency
- No simultaneous speech-processing workload
- P95 based on only 21 observations
- No long-document stress testing


### Section-Aware BM25 Experiment

**Dataset:** 121 segments, 32 questions
(28 answerable, 4 unanswerable).

| Metric | Plain BM25 | Section-aware BM25 |
|---|---:|---:|
| Recall@1 | 17.86% | 25.00% |
| Recall@3 | 85.71% | 85.71% |
| Recall@5 | 85.71% | 85.71% |
| MRR | 0.5179 | 0.5536 |
| Exact Recall@5 | 100% | 100% |
| Paraphrase Recall@5 | 50% | 50% |

**Finding:** Section-aware indexing improves
first-result ranking but does not recover additional
relevant evidence within the top five.

**Next experiment:** Dense embeddings and hybrid
retrieval, using the same evaluation fixture.

### Dense Retrieval - EmbeddingGemma

Hardware: Apple M1 Pro, 32 GB unified memory  
Runtime: Ollama  
Embedding model: embeddinggemma  
Dataset: 121 segments, 32 questions

| Metric | Result |
|---|---:|
| Recall@1 | 57.14% |
| Recall@3 | 100.00% |
| Recall@5 | 100.00% |
| MRR | 0.7798 |
| Exact Recall@5 | 100.00% |
| Paraphrase Recall@5 | 100.00% |
| Indexing time | 2,217.32 ms |
| Mean query latency | 13.50 ms |

Dense retrieval recovered all four paraphrase queries
missed by BM25.

Limitations:
- Small synthetic benchmark
- No concurrent STT/TTS workload
- No persistent embedding cache
- No evaluation on naturally written long documents
- Index construction occurs on every benchmark execution

Next: Hybrid BM25 + dense retrieval using RRF.


### Hybrid Retrieval - Reciprocal Rank Fusion

Dataset: 121 segments, 28 answerable questions.

| Metric | Dense | Hybrid RRF |
|---|---:|---:|
| Recall@1 | 57.14% | 32.14% |
| Recall@3 | 100% | 89.29% |
| Recall@5 | 100% | 89.29% |
| MRR | 0.7798 | 0.6105 |
| Exact Recall@5 | 100% | 100% |
| Paraphrase Recall@5 | 100% | 62.50% |

Hybrid retrieval underperformed dense retrieval,
primarily because lexical rankings promoted section
headings and generic sentences over factual evidence.

Decision: Preserve hybrid RRF as an experimental
baseline. Use dense retrieval as the provisional
preferred retrieval strategy, pending broader evaluation.
