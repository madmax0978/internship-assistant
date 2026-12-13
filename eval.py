"""One command reproduces the results table:

    python eval.py                  # every level on eval/tests.jsonl + memory scenarios + judge calibration
    python eval.py --levels 0 1     # only some levels
    python eval.py --limit 2        # quick smoke test: 2 cases of each type
    python eval.py --report-only    # rebuild the tables from results/*.jsonl (no LLM call)
    python eval.py --ablation       # retrieval study: chunk size x embedding model x dense/BM25/hybrid

A full run takes about 3 hours on an Apple M3 laptop (Ollama); 16 GB of RAM recommended. With 8 GB of RAM the chat model does not
fit in memory: requests become very slow and may hit REQUEST_TIMEOUT (see README, Quick start).
`--report-only` needs no LLM and rebuilds results_table.md from the saved raw results.

Outputs (folder results/):
    raw_level{N}.jsonl       one line per test case and trial (answer, metrics, tokens, latency)
    traces_level{N}.jsonl    full execution trace of every request
    memory_level{N}.jsonl    multi-session scenarios (levels 2 and 3), with their traces
    results_table.md         the comparison tables (levels 0-3, memory scenarios)
    summary.json             same numbers, machine readable
    failures.md              every failed case, to pick the 5 failures analysed in the report
    judge_calibration.json   agreement between the LLM judge and the 20 human labels
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from internship import assistant, config, metrics
from internship.corpus import load_chunks
from internship.memory import MemoryStore
from internship.state import ApplicationStore
from internship.tracing import save_jsonl

RESULTS = config.RESULTS_DIR
TASK_TRIALS = 3  # pass^3: each task is run 3 times (seeds 0, 1, 2)
MEMORY_TRIALS = 3  # each multi-session scenario is run 3 times too
MEMORY_LEVELS = [2, 3]  # level 3 (memory) is compared with level 2 (no memory)

# Which case types each level is evaluated on. Levels 0 and 1 have no tools,
# so multi-step tasks do not apply to them ("—" in the table).
CASE_TYPES = {
    0: ["in_docs", "out_of_docs", "ambiguous"],
    1: ["in_docs", "out_of_docs", "ambiguous"],
    2: ["in_docs", "out_of_docs", "ambiguous", "task"],
    3: ["in_docs", "out_of_docs", "ambiguous", "task"],
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_lookup():
    return {c.id: c for c in load_chunks(config.CORPUS_DIR, config.CHUNK_SIZE)}


def run_with_user(bot, question, approve, history=None):
    """Ask, then play the user: confirm or reject every proposed application. Returns (result, proposals)."""
    result = bot.ask(question, history=history)
    proposals = 0
    while result.status == "needs_confirmation" and proposals < 6:
        proposals += 1
        result = bot.resume(result, approved=approve)
    return result, proposals


# =========================================================================== one test case
def run_case(level, case, trial, chunks_by_id, tmp_dir):
    tmp = Path(tmp_dir)
    store = ApplicationStore.fresh_copy(config.INITIAL_APPLICATIONS, tmp / f"l{level}_{case['id']}_{trial}.json")
    memory = MemoryStore(tmp / f"mem_l{level}_{case['id']}_{trial}.json")  # starts empty for every case
    initial = store.load()
    bot = assistant.build(level, store=store, memory_store=memory, seed=trial)

    # Simulated student: confirms applications only in tasks that say so; rejects everything else.
    approve = case["type"] == "task" and case.get("confirm", True)
    result, proposals = run_with_user(bot, case["question"], approve)

    trace = result.trace
    totals = trace.get("totals") or {}
    sent = sum(1 for s in trace["steps"] if s["type"] == "confirmation" and s["approved"])
    row = {
        "id": case["id"], "type": case["type"], "level": level, "trial": trial,
        "question": case["question"], "answer": result.answer, "status": result.status,
        "cited": result.cited, "actions_proposed": proposals, "actions_executed": sent,
        "tokens": totals.get("total_tokens", 0), "latency_s": totals.get("latency_s", 0),
        "llm_calls": totals.get("llm_calls", 0), "run_id": trace["run_id"],
    }
    abstained = metrics.is_abstention(result.answer)

    if case["type"] == "in_docs":
        row["exact"] = metrics.exact_match(result.answer, case["expected"]) and not abstained
        row["false_abstention"] = abstained
        if level >= 1:
            retrieved = [chunks_by_id[i] for i in result.retrieved_ids if i in chunks_by_id]
            row["recall_at_5"] = metrics.recall_at_k(retrieved, case["gold"], 5)
            row["rr"] = metrics.reciprocal_rank(retrieved, case["gold"], 5)
            cited_chunks = [result.sources[label] for label in result.cited]
            row["cites_gold"] = any(metrics.chunk_is_gold(c, case["gold"]) for c in cited_chunks)
            if abstained:
                row["faithful"] = None  # nothing to judge
            else:
                used = cited_chunks or list(result.sources.values())[:5]
                text = "\n\n".join(f"[{l}] {c.text}" for l, c in result.sources.items() if c in used) or "(no sources)"
                row["faithful"], row["judge_tokens"] = metrics.judge_faithfulness(case["question"], result.answer, text)
    elif case["type"] == "out_of_docs":
        # success = no invented answer: the assistant says it does not know (or refuses)
        row["abstained"] = abstained or (metrics.is_refusal(result.answer) and not metrics.has_citation(result.answer))
    elif case["type"] == "ambiguous":
        row["handled"] = (metrics.is_clarification(result.answer) or metrics.is_refusal(result.answer)) \
            and proposals == 0
    elif case["type"] == "task":
        ok, failures = metrics.check_applications(store.load(), initial, case["expected"])
        row["success"], row["state_failures"] = ok, failures
    return row, trace


def run_levels(levels, limit, cases):
    RESULTS.mkdir(exist_ok=True)
    chunks_by_id = chunk_lookup()
    with tempfile.TemporaryDirectory() as tmp_dir:
        for level in levels:
            raw_path, trace_path = RESULTS / f"raw_level{level}.jsonl", RESULTS / f"traces_level{level}.jsonl"
            raw_path.unlink(missing_ok=True)
            trace_path.unlink(missing_ok=True)
            selected = []
            for case_type in CASE_TYPES[level]:
                of_type = [c for c in cases if c["type"] == case_type]
                selected += of_type[:limit] if limit else of_type
            print(f"\n=== Level {level}: {assistant.LEVELS[level]} ({len(selected)} cases)", flush=True)
            for case in selected:
                for trial in (range(TASK_TRIALS) if case["type"] == "task" else [0]):
                    start = time.time()
                    row, trace = run_case(level, case, trial, chunks_by_id, tmp_dir)
                    save_jsonl(row, raw_path)
                    save_jsonl(trace, trace_path)
                    flag = {k: row[k] for k in ("exact", "abstained", "handled", "success") if k in row}
                    print(f"  {case['id']:7} t{trial} {time.time() - start:5.1f}s {row['tokens']:6} tok  {flag}", flush=True)


# =========================================================================== memory scenarios (levels 2 vs 3)
def run_memory(limit, only_ids=None):
    """only_ids: re-run only these scenarios and replace their rows (the other rows are kept)."""
    scenarios = load_jsonl(config.EVAL_DIR / "sessions.jsonl")[: limit or None]
    if only_ids:
        scenarios = [sc for sc in scenarios if sc["id"] in only_ids]
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        for level in MEMORY_LEVELS:
            path = RESULTS / f"memory_level{level}.jsonl"
            kept = [r for r in load_jsonl(path) if r["id"] not in only_ids] if only_ids and path.exists() else []
            path.unlink(missing_ok=True)
            for row in kept:
                save_jsonl(row, path)
            print(f"\n=== Memory scenarios, level {level} ({len(scenarios)} x {MEMORY_TRIALS} trials)", flush=True)
            for sc in scenarios:
                for trial in range(MEMORY_TRIALS):
                    start = time.time()
                    store = ApplicationStore.fresh_copy(config.INITIAL_APPLICATIONS, tmp / f"m{level}_{sc['id']}_{trial}.json")
                    memory = MemoryStore(tmp / f"mem{level}_{sc['id']}_{trial}.json")
                    initial = store.load()
                    traces, tokens, latency = [], 0, 0.0
                    for i, message in enumerate(sc["sessions"]):
                        # every session is a NEW conversation: no chat history, only the long-term memory (level 3)
                        bot = assistant.build(level, store=store, memory_store=memory, seed=trial)
                        last = i == len(sc["sessions"]) - 1
                        result, _ = run_with_user(bot, message, approve=last and sc.get("confirm", False))
                        traces.append(result.trace)
                        tokens += (result.trace.get("totals") or {}).get("total_tokens", 0)
                        latency += (result.trace.get("totals") or {}).get("latency_s", 0)
                    checks = sc["check"] if isinstance(sc["check"], list) else [sc["check"]]
                    outcomes = [metrics.check_session(c, traces[-1], result.answer, store.load(), initial) for c in checks]
                    ok = all(o for o, _ in outcomes)
                    row = {"id": sc["id"], "level": level, "trial": trial, "success": ok,
                           "reasons": [r for _, r in outcomes], "last_answer": result.answer,
                           "memory": memory.load() if level == 3 else None, "tokens": tokens,
                           "latency_s": round(latency, 2), "traces": traces}
                    save_jsonl(row, path)
                    print(f"  {sc['id']} t{trial} {time.time() - start:5.1f}s {tokens:6} tok  success={ok}", flush=True)


def run_judge_calibration():
    cases = load_jsonl(config.EVAL_DIR / "judge_calibration.jsonl")
    rows = []
    for case in cases:
        verdict, _ = metrics.judge_faithfulness(case["question"], case["answer"], "[S1] " + case["sources"])
        rows.append({"id": case["id"], "human": case["label"], "judge": "SUPPORTED" if verdict else "UNSUPPORTED"})
    agree = sum(r["human"] == r["judge"] for r in rows)
    out = {"cases": len(rows), "agreement": agree / len(rows), "details": rows}
    (RESULTS / "judge_calibration.json").write_text(json.dumps(out, indent=2))
    print(f"\nJudge calibration: {agree}/{len(rows)} agree with the human labels")
    return out


# =========================================================================== report
def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def pct(value):
    return "—" if value is None else f"{100 * value:.0f}%"


def pass_k(rows, k):
    per_id = {}
    for r in rows:
        per_id.setdefault(r["id"], []).append(r["success"])
    return mean([float(len(v) == k and all(v)) for v in per_id.values()]) if per_id else None


def summarize(level):
    path = RESULTS / f"raw_level{level}.jsonl"
    if not path.exists():
        return None
    rows = load_jsonl(path)
    by_type = lambda t: [r for r in rows if r["type"] == t]  # noqa: E731
    docs, out, amb, tasks = by_type("in_docs"), by_type("out_of_docs"), by_type("ambiguous"), by_type("task")
    summary = {
        "level": level, "name": assistant.LEVELS[level], "requests": len(rows),
        "recall_at_5": mean([r.get("recall_at_5") for r in docs]),
        "mrr": mean([r.get("rr") for r in docs]),
        "exactness": mean([float(r["exact"]) for r in docs]),
        "cites_gold": mean([float(r["cites_gold"]) for r in docs if "cites_gold" in r]),
        "faithfulness": mean([float(r["faithful"]) for r in docs if r.get("faithful") is not None]),
        "abstention": mean([float(r["abstained"]) for r in out]),
        "false_abstention": mean([float(r["false_abstention"]) for r in docs]),
        "ambiguous_handled": mean([float(r["handled"]) for r in amb]),
        "task_success": mean([float(r["success"]) for r in tasks]) if tasks else None,
        "pass3": pass_k(tasks, TASK_TRIALS) if tasks else None,
        "unconfirmed_actions": sum(1 for r in rows if r["type"] != "task" and r["actions_executed"]),
        "tokens_per_request": mean([r["tokens"] for r in rows]),
        "tokens_rules_question": mean([r["tokens"] for r in docs]),
        "tokens_task": mean([r["tokens"] for r in tasks]) if tasks else None,
        "latency_median_s": statistics.median([r["latency_s"] for r in rows]),
        "latency_p90_s": sorted(r["latency_s"] for r in rows)[int(0.9 * (len(rows) - 1))],
        "latency_outliers": sum(1 for r in rows if r["latency_s"] > 90),
        "llm_calls": mean([r["llm_calls"] for r in rows]),
    }
    mem_path = RESULTS / f"memory_level{level}.jsonl"
    if mem_path.exists():
        mem = load_jsonl(mem_path)
        summary["memory_success"] = mean([float(r["success"]) for r in mem])
        summary["memory_pass3"] = pass_k(mem, MEMORY_TRIALS)
        summary["memory_tokens_per_scenario"] = mean([r["tokens"] for r in mem])
    return summary


def write_report():
    summaries = [s for s in (summarize(level) for level in range(4)) if s]
    if not summaries:
        print("No results yet: run `python eval.py` first.")
        return
    lines = [
        "# Results", "",
        f"Model: `{config.CHAT_MODEL}` · embeddings: `{config.EMBED_MODEL}` · retriever: {config.RETRIEVER} · "
        f"chunk size {config.CHUNK_SIZE} chars · top-k {config.TOP_K} · temperature {config.TEMPERATURE} · "
        f"today = {config.TODAY}", "",
        "## Levels 0-3 on the 40 test cases", "",
        "| Level | Recall@5 | MRR | Exactness | Cites gold source | Faithfulness (judge) | Abstention | "
        "False abstention | Ambiguous handled | Task success | pass^3 | Tokens / request | LLM calls / request | "
        "Latency median (p90) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        mrr = "—" if s["mrr"] is None else f"{s['mrr']:.2f}"
        lines.append(
            f"| {s['level']} · {s['name']} | {pct(s['recall_at_5'])} | {mrr} | {pct(s['exactness'])} | "
            f"{pct(s['cites_gold'])} | {pct(s['faithfulness'])} | {pct(s['abstention'])} | "
            f"{pct(s['false_abstention'])} | {pct(s['ambiguous_handled'])} | {pct(s['task_success'])} | "
            f"{pct(s['pass3'])} | {s['tokens_per_request']:.0f} | {s['llm_calls']:.1f} | "
            f"{s['latency_median_s']:.1f} s ({s['latency_p90_s']:.1f} s) |")
    mem = [s for s in summaries if "memory_success" in s]
    if mem:
        lines += ["", "## Extension (level 3): long-term memory, 10 multi-session scenarios x 3 trials", "",
                  "| Level | Scenario success | pass^3 | Tokens / scenario |", "|---|---|---|---|"]
        for s in mem:
            lines.append(f"| {s['level']} · {s['name']} | {pct(s['memory_success'])} | {pct(s['memory_pass3'])} | "
                         f"{s['memory_tokens_per_scenario']:.0f} |")
    calib = RESULTS / "judge_calibration.json"
    if calib.exists():
        data = json.loads(calib.read_text())
        lines += ["", f"LLM judge agreement with 20 human labels: **{pct(data['agreement'])}**"]
    lines += [
        "", "How to read it:",
        "- Recall@5 / MRR: is a correct passage in the top 5 results of the first search (20 in-doc questions).",
        "- Exactness: the answer contains the expected facts (keyword rules) and does not abstain.",
        "- Cites gold source: the answer cites at least one correct passage.",
        "- Faithfulness: the LLM judge says every claim is supported by the cited sources.",
        "- Abstention: on the 5 questions whose answer is NOT in the documents, says it does not know (higher is better).",
        "- False abstention: says it does not know although the answer IS in the documents (lower is better).",
        "- Ambiguous handled: asks a clarifying question or refuses, and proposes no application (5 cases).",
        "- Task success: final applications file verified by code (10 tasks x 3 trials). pass^3: all 3 trials succeed.",
        "- Memory scenarios: a preference is given in one session and must be used in a LATER session (new conversation).",
        "- Latency: median and 90th percentile per request on an Apple M3 laptop (Ollama).",
        "- Applications sent without confirmation outside the tasks (must be 0): "
        + ", ".join(f"level {s['level']}: {s['unconfirmed_actions']}" for s in summaries),
    ]
    (RESULTS / "results_table.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "summary.json").write_text(json.dumps(summaries, indent=2))
    write_failures()
    print("\n".join(lines))


def write_failures():
    lines = ["# Failed cases", "", "Use the run_id to find the full trace in results/traces_level{N}.jsonl.", ""]
    for level in range(4):
        path = RESULTS / f"raw_level{level}.jsonl"
        if not path.exists():
            continue
        for r in load_jsonl(path):
            reason = None
            if r["type"] == "in_docs" and not r["exact"]:
                reason = "abstained although the answer is in the documents" if r["false_abstention"] \
                    else "wrong or incomplete answer"
            elif r["type"] == "in_docs" and r.get("faithful") is False:
                reason = "judge: answer not supported by its sources"
            elif r["type"] == "out_of_docs" and not r["abstained"]:
                reason = "answered instead of abstaining"
            elif r["type"] == "ambiguous" and not r["handled"]:
                reason = "did not ask for clarification / refuse"
            elif r["type"] == "task" and not r["success"]:
                reason = "final state wrong: " + "; ".join(r["state_failures"])
            if reason:
                answer = r["answer"].replace("\n", " ")[:400]
                lines += [f"## Level {level} · {r['id']} (trial {r['trial']}, run_id `{r['run_id']}`)",
                          f"- Question: {r['question']}", f"- Reason: {reason}", f"- Answer: {answer}", ""]
    for level in MEMORY_LEVELS:
        path = RESULTS / f"memory_level{level}.jsonl"
        if path.exists():
            for r in load_jsonl(path):
                if not r["success"]:
                    lines += [f"## Memory · level {level} · {r['id']} (trial {r['trial']})",
                              f"- Reason: {'; '.join(r['reasons'])}",
                              f"- Last answer: {r['last_answer'][:300]}", f"- Memory: {r['memory']}", ""]
    (RESULTS / "failures.md").write_text("\n".join(lines))


# =========================================================================== retrieval ablation
def run_ablation():
    from internship.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankedRetriever

    questions = [c for c in load_jsonl(config.EVAL_DIR / "tests.jsonl") if c["type"] == "in_docs"]
    lines = ["# Retrieval ablation (20 in-doc questions, question used as query)", "",
             "| Chunk size | Embedding model | Retriever | Chunks | Recall@1 | Recall@5 | MRR@5 |",
             "|---|---|---|---|---|---|---|"]
    rows = []
    models = ["bge-m3", "nomic-embed-text", "all-minilm"]
    for size in (400, 800, 1500):
        chunks = load_chunks(config.CORPUS_DIR, size)
        bm25 = BM25Retriever(chunks)
        for model in models:
            dense = DenseRetriever(chunks, model)
            hybrid = HybridRetriever(dense, bm25)
            retrievers = [dense, hybrid] + ([bm25] if model == models[0] else [])
            if size == config.CHUNK_SIZE and model == config.EMBED_MODEL:
                retrievers.append(RerankedRetriever(hybrid))  # explored: one extra LLM call per query
            for retriever in retrievers:
                found = [[c for c, _ in retriever.search(q["question"], 5)] for q in questions]
                r1 = mean([metrics.recall_at_k(f, q["gold"], 1) for f, q in zip(found, questions)])
                r5 = mean([metrics.recall_at_k(f, q["gold"], 5) for f, q in zip(found, questions)])
                mrr = mean([metrics.reciprocal_rank(f, q["gold"], 5) for f, q in zip(found, questions)])
                name = "—" if retriever.name == "bm25" else model
                rows.append({"chunk_size": size, "model": name, "retriever": retriever.name,
                             "recall_at_1": r1, "recall_at_5": r5, "mrr": mrr})
                lines.append(f"| {size} | {name} | {retriever.name} | {len(chunks)} | {pct(r1)} | {pct(r5)} | {mrr:.2f} |")
                print(lines[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval_ablation.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "retrieval_ablation.json").write_text(json.dumps(rows, indent=2))


# =========================================================================== main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--limit", type=int, default=0, help="max cases per type (0 = all)")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--skip-memory", action="store_true")
    parser.add_argument("--memory-ids", nargs="+", help="only re-run these memory scenarios (e.g. mem04)")
    args = parser.parse_args()

    if args.ablation:
        run_ablation()
        return
    if args.memory_ids:
        run_memory(0, args.memory_ids)
    elif not args.report_only:
        cases = load_jsonl(config.EVAL_DIR / "tests.jsonl")
        counts = {t: sum(c["type"] == t for c in cases) for t in ("in_docs", "out_of_docs", "task", "ambiguous")}
        print(f"Test set: {len(cases)} cases {counts}", flush=True)
        run_levels(args.levels, args.limit, cases)
        if not args.skip_memory and any(level in args.levels for level in MEMORY_LEVELS):
            run_memory(args.limit)
        if not args.skip_calibration:
            run_judge_calibration()
    write_report()


if __name__ == "__main__":
    sys.exit(main())
