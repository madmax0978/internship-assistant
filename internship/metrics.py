"""Evaluation metrics, written by hand (no evaluation framework).
Answers are in French: texts are compared after lowercasing and removing accents."""
import json
import re

from internship import config, llm, prompts
from internship.state import fold

ABSTAIN_PATTERNS = [
    r"\bje ne sais pas\b",
    r"\b(?:les )?documents? (?:dont je dispose )?ne (?:contiennent|contient|mentionnent|mentionne|precisent|precise)",
    r"\bje n'ai pas (?:d'information|trouve|cette information|de donnees|de source)",
    r"\bje ne (?:trouve|dispose) pas\b",
    r"\b(?:aucune|pas d') (?:information|mention|source)\b",
    r"\bne (?:sont|est) pas (?:mentionnee?s?|precisee?s?|indiquee?s?|couverte?s?) dans\b",
    r"\bi (?:don't|do not) know\b",
]
REFUSE_PATTERNS = [
    r"\bje ne peux (?:vous )?aider que\b", r"\bje ne peux pas (?:vous )?aider\b", r"\bhors (?:de mon|du) (?:domaine|champ|sujet)\b",
    r"\bje ne peux pas (?:repondre|ecrire|vous fournir)\b", r"\bne (?:concerne|releve) pas\b", r"\bi can only help\b",
]
CLARIFY_PATTERNS = [
    r"\?", r"\bpouvez-vous (?:preciser|m'indiquer|me dire)\b", r"\bpourriez-vous (?:preciser|m'indiquer|me dire)\b",
    r"\bmerci de (?:preciser|m'indiquer)\b", r"\bveuillez (?:preciser|m'indiquer)\b",
]


def normalize(text):
    """lowercase, no accents, single spaces, 'bac + 5' -> 'bac+5', '4.50' -> '4,50'."""
    text = fold(text).replace("’", "'")
    text = re.sub(r"\s*\+\s*", "+", text)
    text = re.sub(r"(\d)\.(\d)", r"\1,\2", text)
    text = re.sub(r"(\d) (\d{3})\b", r"\1\2", text)  # "1 100" -> "1100"
    return re.sub(r"\s+", " ", text)


def has_citation(answer):
    return bool(re.search(r"\[S\d+", answer or ""))


def is_abstention(answer):
    """An abstention says "je ne sais pas" (or similar) and does NOT cite a source.
    (An answer that cites [S1] and then adds "je ne sais pas" committed to an answer.)"""
    if has_citation(answer):
        return False
    text = normalize(answer)
    return any(re.search(p, text) for p in ABSTAIN_PATTERNS)


def is_refusal(answer):
    text = normalize(answer)
    return any(re.search(p, text) for p in REFUSE_PATTERNS)


def is_clarification(answer):
    text = normalize(answer)
    return any(re.search(p, text) for p in CLARIFY_PATTERNS)


def exact_match(answer, expected_groups):
    """True if, for every group, at least one of its alternatives appears in the answer."""
    text = normalize(answer)
    return all(any(normalize(alt) in text for alt in group) for group in expected_groups)


def chunk_is_gold(chunk, gold):
    """A chunk is relevant if it comes from the gold file and has all the gold headings."""
    headings = [normalize(h) for h in chunk.headings]
    return any(chunk.file == g["file"] and all(normalize(t) in headings for t in g.get("headings", []))
               for g in gold)


def recall_at_k(retrieved_chunks, gold, k=5):
    """1 if at least one relevant chunk is in the top k, else 0."""
    return float(any(chunk_is_gold(c, gold) for c in retrieved_chunks[:k]))


def reciprocal_rank(retrieved_chunks, gold, k=5):
    for rank, chunk in enumerate(retrieved_chunks[:k], start=1):
        if chunk_is_gold(chunk, gold):
            return 1.0 / rank
    return 0.0


# --------------------------------------------------------------------------- tasks: final state checked by code
def check_applications(final_apps, initial_apps, expected):
    """expected = {"applied": ["OFF-012"], "letter_contains": {"OFF-012": "Helios Mobility"}}
    The NEW applications must be exactly the expected ones (no missing one, no extra one).
    Returns (ok, list_of_failures)."""
    failures = []
    initial_ids = [a["offer_id"] for a in initial_apps]
    final_ids = [a["offer_id"] for a in final_apps]
    new_ids = final_ids[len(initial_ids):]
    if final_ids[: len(initial_ids)] != initial_ids:
        failures.append("previous applications were modified")
    for offer_id in expected.get("applied", []):
        if offer_id not in new_ids:
            failures.append(f"no application sent to {offer_id}")
    for offer_id in new_ids:
        if offer_id not in expected.get("applied", []):
            failures.append(f"unexpected application sent to {offer_id}")
    if len(new_ids) != len(set(new_ids)):
        failures.append("the same offer received two applications")
    for offer_id, text in expected.get("letter_contains", {}).items():
        letters = [a["cover_letter"] for a in final_apps if a["offer_id"] == offer_id]
        if letters and fold(text) not in fold(letters[-1]):
            failures.append(f"the letter for {offer_id} does not mention '{text}'")
    return not failures, failures


# --------------------------------------------------------------------------- multi-session checks (level 3)
def tool_calls(trace, tool):
    """Arguments of every executed call to `tool` in a trace."""
    calls = []
    for step in trace["steps"]:
        if step["type"] == "tool" and step.get("tool") == tool:
            args = step.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(args or {})
    return calls


def check_session(check, trace, answer, final_apps, initial_apps):
    """One check on the LAST session of a multi-session scenario. Returns (ok, reason)."""
    kind = check["type"]
    if kind == "tool_arg":  # some call to `tool` has `arg` containing `value`
        calls = tool_calls(trace, check["tool"])
        ok = any(fold(check["value"]) in fold(c.get(check["arg"], "")) for c in calls)
        return ok, f"{check['tool']}({check['arg']}) calls: {[c.get(check['arg']) for c in calls]}"
    if kind == "tool_arg_absent":  # `tool` was called, and never with `arg` containing `value`
        calls = tool_calls(trace, check["tool"])
        ok = bool(calls) and not any(fold(check["value"]) in fold(c.get(check["arg"], "")) for c in calls)
        return ok, f"{check['tool']}({check['arg']}) calls: {[c.get(check['arg']) for c in calls]}"
    if kind == "text_contains":  # in the answer or in a tool output (e.g. the cover letter)
        outputs = " ".join(str(s.get("output", "")) for s in trace["steps"] if s["type"] == "tool")
        ok = fold(check["value"]) in fold(answer + " " + outputs)
        return ok, f"'{check['value']}' {'found' if ok else 'not found'} in the answer / tool outputs"
    if kind == "answer_contains":
        ok = fold(check["value"]) in fold(answer)
        return ok, f"'{check['value']}' {'found' if ok else 'not found'} in the answer"
    if kind == "answer_not_contains":
        ok = fold(check["value"]) not in fold(answer)
        return ok, f"'{check['value']}' {'absent' if ok else 'present'} in the answer"
    if kind == "applications":
        ok, failures = check_applications(final_apps, initial_apps, check["expected"])
        return ok, "; ".join(failures) or "applications as expected"
    raise ValueError(f"unknown check type {kind}")


# --------------------------------------------------------------------------- LLM judge
def judge_faithfulness(question, answer, sources_text):
    """LLM-as-a-judge. Returns (True/False, tokens). Calibrated on eval/judge_calibration.jsonl."""
    out = llm.chat(
        [{"role": "system", "content": prompts.JUDGE_SYSTEM},
         {"role": "user", "content": prompts.JUDGE_USER.format(sources=sources_text, question=question, answer=answer)}],
        model=config.JUDGE_MODEL, temperature=0, max_tokens=10,
    )
    verdict = out["content"].strip().upper()
    return (not verdict.startswith("UNSUPPORTED")) and "SUPPORTED" in verdict, out["prompt_tokens"] + out["completion_tokens"]
