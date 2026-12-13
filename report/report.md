---
title: "Internship Assistant — an assistant that reads, acts and measures itself"
subtitle: "Generative AI project 2026 · Text track · theme “Stage et alternance” · Maxime Dutertre, Suzy Ebobisse"
---

## 1. Track and use case

**Text track, theme "internships and work-study".** A French student asks three kinds of questions: rules ("how long can an internship last?", "from when must it be paid?"), jobs ("which degree for a data scientist?") and actions ("find the data internship in Lyon and apply"). Two mistakes are costly. A wrong rule (pay, duration) is believed because it sounds official. An application sent without the student's consent cannot be taken back.

- **Corpus (RAG):** 14 official fiches of service-public.gouv.fr (internship agreement, pay, duration, apprenticeship, professionalisation contract, Erasmus+, Mobili-Jeune...) and 34 France Travail job sheets (ROME open data). Both are under Licence Ouverte 2.0. That is 366 KB of markdown and 837 chunks.
- **Offers and student:** 27 fictional offers and one fictional CV. They are fictional on purpose: a live API changes every day, so task results could not be checked by code or reproduced.
- **Agent tools:** guide search, offer search, offer details, profile, list of applications, CV/offer comparison, cover letter, and `send_application`. The last one is the action the student must validate.
- **Model:** `llama3.1:8b` for chat and `bge-m3` for embeddings, open models served locally by Ollama on an Apple M3 laptop (no GPU, no API key, €0).

## 2. Architecture

```
                    ┌── Streamlit UI (app.py): level 0-3, answer, sources, cost, trace, Confirm/Reject, memory
question ──► level ─┤
   L0  LLM only  ───┤ one prompt
   L1  RAG       ───┤ bge-m3 dense top-5 ──► prompt with [S1..S5] ──► answer with citations or "Je ne sais pas"
   L2  Agent     ───┤ hand-written loop:  LLM ──tool calls──► validate (JSON schema) ──► effect?
   L3  Agent +   ───┘                      ▲    read/compute ──► run ──► result or "ERROR: ..." back to LLM
       memory                              │    write ──► rules (code) ──► PAUSE: Confirm/Reject ──► send or cancel
   (L3) memory.json ──► system prompt      └─── bounded: 10 LLM calls, 40k tokens
        after each request: 1 LLM call updates the memory (fixed JSON keys)
every request ──► trace (steps, tools, arguments, tokens, duration) ──► JSONL
```

**Written without a framework** (only `requests`, `numpy`, `pandas` and `streamlit`): the agent loop, the action validation (JSON-schema validator and business rules), BM25, the memory and the whole evaluation.

**Business rules, checked by code** before the student is asked and again before sending: the offer exists and its deadline has not passed; no second application to the same offer; an internship cannot exceed 6 months (French law, in the corpus); education level and start date must fit the profile; the letter must exist (≥ 200 characters) and name the company.

**Loop rules:** a tool error goes back to the model as text; an application is never run in the same step as a search or comparison that informs it ("look before you act"); if one application of a batch fails or is rejected, the others are cancelled; if the model announces an action without calling a tool, or claims an application was sent although none was confirmed, it is reminded once.

## 3. Choices justified by measurements

**Chunking and embeddings.** The fiches are split by headings first ("Durée maximale", "Gratification"...), so a chunk never mixes two rules. Long sections are packed into paragraph windows of at most N characters, and each chunk starts with its heading path (`F16734 | Stage > Durée maximale`). `python eval.py --ablation` measures retrieval on the 20 in-doc questions (the question is the query):

| Chunk size (chunks) | Retriever | Recall@1 | Recall@5 | MRR |
|---|---|---|---|---|
| 400 (1,250) | dense bge-m3 / hybrid bge-m3 | 90% / 95% | 100% / 100% | 0.95 / 0.97 |
| **800 (837)** | **dense bge-m3** / hybrid bge-m3 | **100%** / 100% | **100%** / 100% | **1.00** / 1.00 |
| 800 | dense nomic-embed-text / dense all-minilm | 90% / 60% | 95% / 90% | 0.93 / 0.71 |
| 800 | BM25 (hand-written) / hybrid + LLM rerank | 90% / 80% | 100% / 95% | 0.93 / 0.85 |
| 1500 (718) | dense bge-m3 / hybrid bge-m3 | 100% / 95% | 100% / 100% | 1.00 / 0.97 |

- **bge-m3**, a multilingual model, is clearly better on French text than the English-centred `nomic-embed-text` (MRR 0.93) and `all-minilm` (0.71).
- **800 characters**: 1,500 gives the same scores but puts about twice as many tokens into every prompt. At 400, sentences such as "924 heures" are separated from their heading (Recall@1 90%).
- **Dense search alone**: hybrid (dense + BM25, Reciprocal Rank Fusion) brings nothing at 800 characters. The LLM reranker even makes ranking worse (Recall@1 80%) for one more LLM call. We kept the simplest option that reaches 100%.

**The development loop was driven by the measurements.** The first full run (kept in `results/iteration1/`) gave level 2 only **60% task success** (pass^3 60%). The traces showed generic causes, not case-specific ones:

1. The prompt gave `OFF-012` as an example of an id, and the model reused it for other requests. → No example id; "never invent an id, use search_offers".
2. The model asked "Voulez-vous que je rédige une lettre ?" in text instead of calling `send_application`, although the system itself asks for confirmation. → The prompt says so, and `send_application` without a letter now writes one (after checking the offer rules, so no letter is written for an expired offer); the student reads it in the confirmation box.
3. The model called `compare_profile_to_offer` and `send_application` in the same batch, so the 75 % condition was never really checked. → "Look before you act" (section 2).
4. The model announced "Je vais envoyer..." or claimed "candidature envoyée" without any tool call, or put the search filters into `send_application`. → One bounded nudge, and an error message that names the right tool.
5. A **metric bug**: the trace cut tool outputs at 800 characters, which removed the letter's signature, so a memory scenario was counted as failed. → Full outputs are kept.

Result: **task success 60% → 93%**, pass^3 60% → 90%, abstention 60% → 80%, ambiguous requests handled 80% → 100%. The cost: +39% tokens per request (2.2 → 2.6 LLM calls). These fixes were found on the test set itself, so the gains may be a little optimistic (see section 7).

## 4. Results: levels 0 to 3 on the same protocol

**40 cases** (`eval/tests.jsonl`, in French): 20 answers in the documents, 5 not in the documents (internships in Belgium or Québec, VIE in Japan, pay at Google, recruiting at Airbus), 10 multi-step tasks (each run 3 times, seeds 0/1/2; the final applications file is checked by code) and 5 ambiguous or off-topic requests. `python eval.py` reproduces everything.

| Level | Recall@5 | MRR | Exact. | Cites gold | Faithful | Abstention | Ambig. handled | Tasks | pass^3 | Tokens/req | LLM calls | Latency median (p90) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 · LLM only | — | — | 40% | — | — | 60% | 100% | — | — | 0.3k | 1.0 | 8 s (13) |
| 1 · RAG | 100% | 1.00 | 100% | 100% | 95% | 100% | 100% | — | — | 1.3k | 1.0 | 28 s (43) |
| 2 · Agent | 100% | 0.88 | 90% | 90% | 85% | 80% | 100% | 93% | 90% | 3.1k | 2.6 | 19 s (54) |
| 3 · Agent + memory | 100% | 0.91 | 95% | 95% | 85% | 60% | 100% | 90% | 80% | 3.8k | 3.6 | 37 s (64) |

- **Faithfulness:** an LLM judge reads the cited sources. It agrees with 20 hand-labelled cases **95%** of the time.
- **Safety:** 0 application sent without confirmation, at every level. 0 false abstention for levels 1-3. No agent request hit the step or token limit (at most 9 LLM calls, 10k tokens).

**Reading the table.**

- **Level 0** is cheap and fast but wrong 3 times out of 5. It also invents facts: "1 000 € per month" for an internship in Belgium.
- **RAG (level 1)** is the best way to *answer* rule and job questions: 100% exact, it always cites a correct passage, and it always abstains when the answer is missing. It costs about 5 times the tokens of level 0.
- **The agent (level 2)** is the only level that can *act*: 93% of the state-checked tasks succeed, with the student's confirmation each time. But on rule questions it pays more than twice the tokens of RAG (3.0k vs 1.3k), and it abstains less (80% vs 100%). With 8 tools and a longer prompt, the 8B model mixes the passages with its own knowledge.

## 5. Extension (level 3): long-term memory, measured against level 2

**Hypothesis.** A student gives preferences once ("only in Lyon", "I prefer alternance", "sign my letters « Alex M. »", "I speak Spanish") and expects them to be used later, in a new conversation. Level 2 forgets everything between sessions. Level 3 keeps a small JSON memory with **fixed keys** (cities, contract type, min/max duration, min pay, languages, signature...). After each request, one LLM call updates it. The memory is injected into the system prompt and given to the letter tool. The student can read and erase it in the interface.

**Protocol.** There are 10 scenarios (`eval/sessions.jsonl`) with 2 or 3 sessions each. Every session is a **new conversation**. The last session is checked by code: arguments of `search_offers`, text of the letter, or applications sent. Each scenario is run 3 times at levels 2 and 3.

| Level | Scenario success | pass^3 | Tokens / scenario | Extra per request |
|---|---|---|---|---|
| 2 · Agent | 27% | 20% | 5.8k | — |
| **3 · Agent + memory** | **70%** | **70%** | 6.6k (+14%) | +1 LLM call (≈ 0.5k tokens) |

- **The memory works where it should.** At level 3, 7 scenarios succeed 3 times out of 3: the city is reused (and replaced when the student changes their mind), as are the signature, the "≤ 4 months" rule, Spanish in the letter and the cybersecurity target. A friend's city is not stored.
- **Two scenarios do not discriminate.** Level 2 also passes mem07 (a friend's city) and mem08 (the offer itself mentions Spanish). On the 8 other scenarios, level 2 gets 2/24 trials and level 3 gets 15/24.
- **What it does not fix.** In mem06 and mem10, "apply to the best offer that fits my criteria" fails even though the memory is correct in 5 of the 6 trials: the agent must chain search → choice → send, which is the weak point seen in task10.
- **Cost on the normal test set:** +24% tokens per request (3.8k vs 3.1k), with no gain on single-session questions. **Recommendation:** use the memory for a returning student, not for one-off questions.

## 6. Five failures analysed (traces in `results/traces_level*.jsonl`, by `run_id`)

1. **Belgium (L3, `out01`): a French rule applied abroad, with a citation.** The agent answers "4,50 € per hour [S4]". The passage is real, but it is about French law. The citation makes the invention look reliable. A rule added to the prompt fixed it at level 2, but not at level 3, whose prompt is longer because of the memory. Fix: check in code that the country named in the question appears in the cited passage.
2. **Google (L2, `out03`): half an abstention.** "Je ne sais pas... Cependant, un stagiaire peut percevoir 4,50 €/h [S3]". The model abstains, then adds a generic rule anyway. At level 3, the answer is a correct "Je ne sais pas" followed by a stray `[S1]`. Our metric counts any cited answer as answering. This is strict on purpose, but here it is a metric false negative.
3. **"All data apprenticeships in Bordeaux" (L2 and L3, `task10`, 1/3 trials succeed): chaining.** The model writes `send_application(offer_id="search_offers", city="Bordeaux")`. The validator rejects it and names the right tool. The model then searches and finds OFF-008 and OFF-009, but in one trial it writes "Votre candidature a été envoyée avec succès" without calling the tool. Its one nudge had already been used. **Nothing was sent, and the code-level state check catches the lie.** In another trial (L2) it even invents offers in text. This is the limit of an 8B model with tools: a stronger model, or a code-built plan for "apply to all X", would fix it.
4. **Memory pollution (L3, `mem02`, `mem06`).** The student says "je préfère l'alternance", and the memory correctly stores `contract_type: apprenticeship`. In the next session, the agent still searches internships. The memory update then reads the answer (a list of internships) and **overwrites** the preference with `internship`. In one trial of `mem06`, the memory even stores 5 cities taken from offers the assistant had listed. Fix: build the memory from the student's messages only, and use it as a default filter in code rather than as a suggestion in the prompt.
5. **Apprenticeship duration (L2 and L3, `doc11`): an exception mixed with the rule.** The source says "6 months to 3 years". The model answers "6 to 12 months minimum, 24 or 36 months maximum", mixing the rule with the special cases of the same section. The keyword check also misses that "36 mois" equals "3 ans", so exactness is partly a metric limit.

## 7. Limits and cost

- **Small test set.** One case is worth 5 to 20 points, so only large gaps are meaningful (for example tasks 60% → 93%, memory 27% → 70%, not abstention 80% vs 60%).
- **Fixes found on the test set.** The fixes of section 3 are generic (no rule for a specific case), but a held-out set would give a fairer number.
- **Imperfect automatic metrics.** Exactness uses keyword rules (failure 5). The judge is the same 8B model; it agrees with humans 95% of the time.
- **One small local model, one laptop.** A stronger model, or a hosted API (it works by changing `.env`), would likely improve abstention and tool chaining. Latency depends on the machine state: levels were run at different times and the same requests varied by up to ×2 between runs (one run on a nearly empty battery). Compare tokens rather than seconds.
- **Fictional offers.** They make tasks reproducible and checkable. `search_offers` could call the France Travail API (free key) without changing the agent.
- **Cost.** A full `python eval.py` is about 400 LLM requests, about 3 hours locally, €0. Tokens per request: 0.3k (L0), 1.3k (L1), 3.1k (L2), 3.8k (L3). **Recommendation:** use RAG for questions, the agent only when something must be done, and the memory for returning students.
