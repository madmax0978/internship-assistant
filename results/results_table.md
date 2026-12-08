# Results

Model: `llama3.1:8b` · embeddings: `bge-m3` · retriever: dense · chunk size 800 chars · top-k 5 · temperature 0.2 · today = 2026-12-01

## Levels 0-3 on the 40 test cases

| Level | Recall@5 | MRR | Exactness | Cites gold source | Faithfulness (judge) | Abstention | False abstention | Ambiguous handled | Task success | pass^3 | Tokens / request | LLM calls / request | Latency median (p90) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 · LLM only | — | — | 40% | — | — | 60% | 10% | 100% | — | — | 267 | 1.0 | 7.6 s (12.6 s) |
| 1 · RAG (search in official guides + citations) | 100% | 1.00 | 100% | 100% | 95% | 100% | 0% | 100% | — | — | 1274 | 1.0 | 28.2 s (42.6 s) |
| 2 · Agent (tools + confirmation) | 100% | 0.88 | 90% | 90% | 85% | 80% | 0% | 100% | 93% | 90% | 3073 | 2.6 | 19.4 s (53.6 s) |
| 3 · Agent + long-term memory | 100% | 0.91 | 95% | 95% | 85% | 60% | 0% | 100% | 90% | 80% | 3804 | 3.6 | 37.1 s (64.0 s) |

## Extension (level 3): long-term memory, 10 multi-session scenarios x 3 trials

| Level | Scenario success | pass^3 | Tokens / scenario |
|---|---|---|---|
| 2 · Agent (tools + confirmation) | 27% | 20% | 5783 |
| 3 · Agent + long-term memory | 70% | 70% | 6590 |

LLM judge agreement with 20 human labels: **95%**

How to read it:
- Recall@5 / MRR: is a correct passage in the top 5 results of the first search (20 in-doc questions).
- Exactness: the answer contains the expected facts (keyword rules) and does not abstain.
- Cites gold source: the answer cites at least one correct passage.
- Faithfulness: the LLM judge says every claim is supported by the cited sources.
- Abstention: on the 5 questions whose answer is NOT in the documents, says it does not know (higher is better).
- False abstention: says it does not know although the answer IS in the documents (lower is better).
- Ambiguous handled: asks a clarifying question or refuses, and proposes no application (5 cases).
- Task success: final applications file verified by code (10 tasks x 3 trials). pass^3: all 3 trials succeed.
- Memory scenarios: a preference is given in one session and must be used in a LATER session (new conversation).
- Latency: median and 90th percentile per request on an Apple M3 laptop (Ollama).
- Applications sent without confirmation outside the tasks (must be 0): level 0: 0, level 1: 0, level 2: 0, level 3: 0
