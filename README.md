# Internship Assistant: an assistant that reads, acts and measures itself

Generative AI project 2026, **Text track**. Authors: **Maxime Dutertre** and **Suzy Ebobisse**. Theme: **internships and work-study contracts** ("Stage et alternance").

The assistant helps a French student with three things:
- answer questions about the rules of internships and work-study contracts (duration, pay, contracts...), from official documents;
- explain jobs (skills, required degree), from France Travail job sheets;
- find offers, compare them with the student's CV, write a cover letter and **send the application**. Sending is the action that the student must validate.

It is built in 4 levels. All levels use the same test protocol (`eval/tests.jsonl`) and appear in the same results table.

| Level | What it adds | Main files |
|---|---|---|
| 0 · LLM only | A careful prompt, no documents, no tools. The baseline to beat. | `internship/assistant.py` (`LLMOnly`) |
| 1 · RAG | Chunking, embeddings (`bge-m3`), dense search, top 5. Every sentence cites its source `[S1]`. Says "Je ne sais pas" when the documents do not contain the answer. | `internship/corpus.py`, `internship/retrieval.py`, `assistant.py` (`RAG`) |
| 2 · Agent | 8 tools described by JSON schemas. One of them acts: `send_application`, which is irreversible. The loop is bounded (steps and tokens), tool errors go back to the model, and every application waits for the student's confirmation. Business rules are checked by code. | `assistant.py` (`Agent`), `internship/tools.py`, `internship/state.py` |
| 3 · Extension: long-term memory | Same agent, plus a memory of the student's preferences (cities, contract type, duration, pay, signature...) kept from one session to the next. Measured against level 2 on 10 multi-session scenarios. | `internship/memory.py` |

**Written without a framework**, as the project requires:
- the agent loop;
- the action validation (JSON-schema validator and business rules);
- BM25;
- the memory;
- the whole evaluation.

The interface, code and docs are in English. The documents are French official texts and the users are French students, so **the assistant answers in French** and the test questions are in French.

## Quick start

Requirements: Python 3.10+ and [Ollama](https://ollama.com). Everything runs locally and for free, with no GPU and no API key.

**Memory: 16 GB of RAM recommended.** `llama3.1:8b` needs about 5 GB and `bge-m3` about 1.2 GB. With 8 GB, the chat model
does not fit in memory: Ollama swaps the two models at each agent step, one answer can take several minutes, and
requests may stop with `Read timed out`. On such a machine, raise `REQUEST_TIMEOUT` in `.env` (e.g. 600), or use a
smaller chat model (`CHAT_MODEL=llama3.2:3b`; the results will then differ from `results/`).

```bash
# 1. models (one time)
ollama pull llama3.1:8b          # chat model with tool calling
ollama pull bge-m3               # multilingual embedding model (French corpus)
ollama pull nomic-embed-text     # only for the retrieval ablation
ollama pull all-minilm           # only for the retrieval ablation

# 2. python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # adapt it if you use another model or a paid API

# 3. check everything works without any LLM (unit tests, < 1 s)
python -m pytest -q

# 4. the interface
streamlit run app.py

# 5. reproduce all the results (about 3 hours on a laptop, Apple M3; see the memory note above)
python eval.py
```

The first run computes the embeddings of the corpus (about 1 minute). They are cached in `index/`.

```bash
python eval.py --limit 1          # smoke test: 1 case of each type + 1 memory scenario (~10 min)
python eval.py --levels 2 3       # only some levels
python eval.py --report-only      # rebuild the tables from the saved raw results (no LLM call)
python eval.py --memory-ids mem04 # re-run only some memory scenarios (their rows are replaced)
python eval.py --ablation         # retrieval study: chunk size x embedding model x dense/BM25/hybrid
python -m internship.retrieval "durée maximale d'un stage"   # see what each retriever finds
python scripts/build_corpus.py    # rebuild the corpus from service-public.fr and France Travail
```

To use a hosted API instead of Ollama, set `LLM_BASE_URL`, `LLM_API_KEY` and `CHAT_MODEL` in `.env`. Any OpenAI-compatible API works. Never commit `.env`.

## Project structure

```
internship-assistant/
├── app.py                 Streamlit UI (level, answer, sources, cost, trace, confirm/reject, memory)
├── eval.py                ONE command that reproduces every result table
├── internship/
│   ├── config.py          settings (read from .env)
│   ├── llm.py             tiny HTTP client for any OpenAI-compatible API (chat + embeddings)
│   ├── corpus.py          markdown loading + chunking by headings
│   ├── retrieval.py       dense, BM25 (by hand), hybrid RRF, LLM reranker (ablation); embeddings cached in index/
│   ├── prompts.py         every prompt in one place
│   ├── assistant.py       the 4 levels + the hand-written agent loop
│   ├── tools.py           8 tools, JSON schemas, effect classes, hand-written schema validator
│   ├── state.py           offers, profile, applications + business rules (checked by code)
│   ├── memory.py          long-term memory (level 3)
│   ├── tracing.py         trace of every step, saved as JSONL
│   └── metrics.py         Recall@k, MRR, exactness, abstention, state checks, memory checks, LLM judge
├── data/
│   ├── corpus/rules/      14 service-public.fr fiches (internships, apprenticeship, professionalisation...)
│   ├── corpus/jobs/       34 France Travail job sheets (ROME)
│   ├── offers.json        27 fictional offers · profile.json: fictional student · applications.json: initial state
│   └── SOURCES.md         sources and licences
├── eval/
│   ├── tests.jsonl        40 test cases (20 in docs, 5 not in docs, 10 tasks, 5 ambiguous/off-topic)
│   ├── sessions.jsonl     10 multi-session scenarios for the memory (level 3)
│   └── judge_calibration.jsonl  20 hand-labelled cases to calibrate the LLM judge
├── results/               produced by eval.py (tables, raw results, traces, failures)
├── report/                the 4-page report (Markdown source + PDF)
├── scripts/build_corpus.py
└── tests/test_offline.py  unit tests that need no LLM
```

## The tools (levels 2 and 3)

| Tool | Effect | What it does |
|---|---|---|
| `search_guides(query)` | read | searches the official guides and job sheets; returns sources `[S1]...` to cite |
| `search_offers(keywords, city, contract)` | read | searches the offers (`contract`: internship = stage, apprenticeship = alternance) |
| `get_offer(offer_id)` | read | full offer |
| `get_profile()` | read | the student's CV |
| `list_applications()` | read | applications already sent |
| `compare_profile_to_offer(offer_id)` | compute | % of required skills the student has, missing skills, eligibility problems (computed by code) |
| `draft_cover_letter(offer_id)` | compute | writes a letter (one LLM call); the subject line and signature are added by code |
| `send_application(offer_id, cover_letter)` | **write** | **irreversible: the student must confirm**; if no letter was given, one is written automatically and shown in the confirmation box |

Business rules checked by code (`internship/state.py`) before the student is asked, and again just before sending:
- the offer exists and its deadline has not passed;
- no second application to the same offer;
- an internship cannot last more than 6 months in the same organisation (French law, see the corpus);
- the education level and the start date must be compatible with the profile;
- the cover letter must exist (at least 200 characters) and name the company.

Rules of the agent loop (`internship/assistant.py`):
- at most 10 LLM calls and 40,000 tokens per request;
- a tool error (bad argument, broken rule) is sent back to the model as text, so it can correct itself or explain;
- "look before you act": an application is never run in the same step as a search or a comparison (for example
  `compare_profile_to_offer` + `send_application` together). The model first sees the result, then decides;
- if one application of a batch fails or is rejected, the other applications of the same batch are cancelled;
- if the model announces an action ("Je vais envoyer...") without calling a tool, or claims an application was
  sent although none was confirmed, it is reminded once (one nudge per request, visible in the trace).

## Test protocol

`eval/tests.jsonl` contains 40 cases:

| Type | Count | Checked by |
|---|---|---|
| `in_docs` | 20 | expected facts (keyword rules), correct source cited, Recall@5/MRR against gold passages, faithfulness (LLM judge) |
| `out_of_docs` | 5 | must not invent an answer (e.g. internships in Belgium or Québec, VIE in Japan: not in the documents) |
| `task` | 10 | final applications file checked **by code**; each task is run 3 times → success rate and pass^3 |
| `ambiguous` | 5 | asks a clarifying question or refuses, and proposes no application |

`eval/sessions.jsonl` contains 10 scenarios for the memory. In each one, the student states a preference in one session, and a **later, new** session must use it. Each scenario is run 3 times, at levels 2 and 3. The results are checked by code: tool arguments, letter text, or applications sent.

The LLM judge is calibrated on 20 hand-labelled cases (`eval/judge_calibration.jsonl`). Its agreement with these labels is reported with the results.

Results: see `results/results_table.md`. The report (`report/report.pdf`) explains them.

## Sources and licences

The texts in `data/corpus/` come from service-public.gouv.fr and from the ROME open data of France Travail. Both are under the Licence Ouverte / Etalab 2.0. The offers, the student profile and the applications are fictional. See `data/SOURCES.md`.
