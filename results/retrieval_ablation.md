# Retrieval ablation (20 in-doc questions, question used as query)

| Chunk size | Embedding model | Retriever | Chunks | Recall@1 | Recall@5 | MRR@5 |
|---|---|---|---|---|---|---|
| 400 | bge-m3 | dense | 1250 | 90% | 100% | 0.95 |
| 400 | bge-m3 | hybrid | 1250 | 95% | 100% | 0.97 |
| 400 | — | bm25 | 1250 | 90% | 100% | 0.94 |
| 400 | nomic-embed-text | dense | 1250 | 85% | 100% | 0.91 |
| 400 | nomic-embed-text | hybrid | 1250 | 100% | 100% | 1.00 |
| 400 | all-minilm | dense | 1250 | 80% | 90% | 0.84 |
| 400 | all-minilm | hybrid | 1250 | 90% | 100% | 0.93 |
| 800 | bge-m3 | dense | 837 | 100% | 100% | 1.00 |
| 800 | bge-m3 | hybrid | 837 | 100% | 100% | 1.00 |
| 800 | — | bm25 | 837 | 90% | 100% | 0.93 |
| 800 | bge-m3 | hybrid+rerank | 837 | 80% | 95% | 0.85 |
| 800 | nomic-embed-text | dense | 837 | 90% | 95% | 0.93 |
| 800 | nomic-embed-text | hybrid | 837 | 95% | 100% | 0.97 |
| 800 | all-minilm | dense | 837 | 60% | 90% | 0.71 |
| 800 | all-minilm | hybrid | 837 | 70% | 95% | 0.80 |
| 1500 | bge-m3 | dense | 718 | 100% | 100% | 1.00 |
| 1500 | bge-m3 | hybrid | 718 | 95% | 100% | 0.97 |
| 1500 | — | bm25 | 718 | 90% | 95% | 0.93 |
| 1500 | nomic-embed-text | dense | 718 | 85% | 100% | 0.91 |
| 1500 | nomic-embed-text | hybrid | 718 | 95% | 100% | 0.97 |
| 1500 | all-minilm | dense | 718 | 60% | 85% | 0.70 |
| 1500 | all-minilm | hybrid | 718 | 70% | 90% | 0.78 |
