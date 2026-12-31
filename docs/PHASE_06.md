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
