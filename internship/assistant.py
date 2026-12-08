"""The four levels of the assistant, all with the same interface:

    result = assistant.ask(question, history=[...])
    while result.status == "needs_confirmation":
        result = assistant.resume(result, approved=True or False)

Level 0  LLM only             : one prompt, no documents, no tools.
Level 1  RAG                  : retrieval (top 5) in the official guides + answer with citations + abstention.
Level 2  Agent                : hand-written tool loop (8 tools, one that acts: send_application) with confirmation.
Level 3  Agent + long-term memory : same agent, plus a memory of the student's preferences kept between sessions.
"""
import json
import re
import time
from dataclasses import dataclass, field

from internship import config, llm, prompts, tools
from internship.retrieval import get_retriever
from internship.tracing import Trace

LEVELS = {
    0: "LLM only",
    1: "RAG (search in official guides + citations)",
    2: "Agent (tools + confirmation)",
    3: "Agent + long-term memory",
}


@dataclass
class Result:
    answer: str
    status: str  # "done" | "needs_confirmation" | "max_steps" | "token_budget" | "error"
    trace: dict
    sources: dict = field(default_factory=dict)  # "S1" -> Chunk (all sources shown to the model)
    pending: dict = None  # the action waiting for confirmation
    retrieved_ids: list = field(default_factory=list)  # chunk ids of the first search (for Recall@k)
    _state: dict = None  # internal: what the agent needs to resume

    @property
    def cited(self):
        """Source labels cited in the answer, e.g. ['S1', 'S3']."""
        labels = []
        for group in re.findall(r"\[([^\]]+)\]", self.answer or ""):
            for label in re.findall(r"S\d+", group):
                if label in self.sources and label not in labels:
                    labels.append(label)
        return labels


def _llm_step(trace, messages, tools_spec=None, seed=0):
    out = llm.chat(messages, tools=tools_spec, seed=seed)
    trace.add(
        "llm",
        prompt_tokens=out["prompt_tokens"],
        completion_tokens=out["completion_tokens"],
        duration_s=round(out["latency_s"], 2),
        output=(out["content"] or "")[:500],
        tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                    for c in out["tool_calls"]],
    )
    return out


def _history_messages(history):
    return [{"role": m["role"], "content": m["content"]} for m in (history or [])][-6:]


# =========================================================================== level 0
class LLMOnly:
    level = 0

    def __init__(self, seed=0):
        self.seed = seed

    def ask(self, question, history=None):
        trace = Trace(self.level, question)
        messages = [{"role": "system", "content": prompts.LEVEL0_SYSTEM}, *_history_messages(history),
                    {"role": "user", "content": question}]
        try:
            out = _llm_step(trace, messages, seed=self.seed)
            return Result(out["content"].strip(), "done", trace.finish(out["content"], "done"))
        except llm.LLMError as exc:
            return Result(f"Error: {exc}", "error", trace.finish(str(exc), "error"))


# =========================================================================== level 1
class RAG:
    level = 1

    def __init__(self, retriever_kind=None, seed=0):
        self.retriever = get_retriever(retriever_kind or config.RETRIEVER)
        self.seed = seed

    def ask(self, question, history=None):
        trace = Trace(self.level, question)
        try:
            start = time.time()
            hits = self.retriever.search(question, config.TOP_K)
            trace.add("retrieval", query=question, retriever=self.retriever.name,
                      results=[{"id": c.id, "source": c.label, "score": round(s, 3)} for c, s in hits],
                      duration_s=round(time.time() - start, 2))
            sources = {f"S{i + 1}": c for i, (c, _) in enumerate(hits)}
            context = "\n\n".join(f"[{label}] ({c.label})\n{c.text}" for label, c in sources.items())
            messages = [{"role": "system", "content": prompts.LEVEL1_SYSTEM}, *_history_messages(history),
                        {"role": "user", "content": prompts.LEVEL1_USER.format(sources=context, question=question, abstain=prompts.ABSTAIN)}]
            out = _llm_step(trace, messages, seed=self.seed)
            answer = out["content"].strip()
            return Result(answer, "done", trace.finish(answer, "done"), sources=sources,
                          retrieved_ids=[c.id for c, _ in hits])
        except llm.LLMError as exc:
            return Result(f"Error: {exc}", "error", trace.finish(str(exc), "error"))


# =========================================================================== levels 2 and 3
def _parse_text_tool_call(content):
    """Small open models sometimes write the tool call as JSON text instead of a real tool call."""
    # Look for a JSON object anywhere in the text, e.g. 'I will do it. {"name": "send_application", ...}'
    # Seen formats: {"name": ..., "parameters": {...}} and {"function": ..., "arguments": {...}}
    decoder = json.JSONDecoder()
    for start in [m.start() for m in re.finditer(r"\{", content or "")]:
        try:
            data, _ = decoder.raw_decode(content[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        name = data.get("name") if isinstance(data.get("name"), str) else data.get("function")
        if isinstance(name, str) and name in tools.TOOLS:
            args = data.get("parameters", data.get("arguments", {}))
            return [{"id": "text_call", "function": {"name": name, "arguments": json.dumps(args)}}]
    return None


# "Je vais envoyer...", "Je vais d'abord rechercher..." : the model announces an action but calls no tool.
ANNOUNCED_ACTION = re.compile(
    r"\bje vais (?:maintenant |d'abord |donc |vous aider à |t'aider à )?"
    r"(?:envoyer|postuler|appeler|rechercher|chercher|vérifier|comparer|rédiger)", re.IGNORECASE)

# "Votre candidature a été envoyée avec succès" while no application was confirmed in this request.
CLAIMED_SENT = re.compile(r"(?:a|ont) été (?:bien )?envoyée|envoyée avec succès|candidature est envoyée", re.IGNORECASE)


def _nudge_for(state, content):
    """One nudge per request (bounded). Returns the nudge text or None."""
    if state.get("nudged") or not content:
        return None
    sent = any(s["type"] == "confirmation" and s["approved"] for s in state["trace"].data["steps"])
    if CLAIMED_SENT.search(content) and not sent:
        return prompts.FALSE_CLAIM_NUDGE
    if ANNOUNCED_ACTION.search(content):
        return prompts.ACT_NUDGE
    return None


class Agent:
    """Hand-written agent loop (no framework).

    Loop: ask the LLM -> if it calls tools, validate and run them -> send results back -> repeat.
    Bounded by MAX_STEPS LLM calls and MAX_TOKENS_PER_REQUEST tokens.
    A WRITE tool is never run directly: the loop pauses and returns status
    'needs_confirmation'; `resume(result, approved)` continues after the user's answer.
    With a memory_store (level 3), the memory is added to the prompt, and updated after each request.
    """

    def __init__(self, level=2, retriever_kind=None, store=None, memory_store=None, seed=0):
        self.level = level
        self.retriever = get_retriever(retriever_kind or config.RETRIEVER)
        self.store = store
        self.memory_store = memory_store
        self.seed = seed

    # ---------------------------------------------------------------- public API
    def ask(self, question, history=None):
        trace = Trace(self.level, question)
        memory = self.memory_store.load() if self.memory_store else {}
        memory_block = prompts.MEMORY_BLOCK.format(memory=self.memory_store.as_text()) if self.memory_store else ""
        if self.memory_store:
            trace.add("memory_read", memory=memory)
        ctx = tools.ToolContext(self.store, self.retriever, memory=memory)
        system = prompts.AGENT_SYSTEM.format(today=config.TODAY, memory_block=memory_block)
        messages = [{"role": "system", "content": system}, *_history_messages(history),
                    {"role": "user", "content": question}]
        state = {"messages": messages, "ctx": ctx, "trace": trace, "queue": [], "pending": None,
                 "question": question}
        return self._loop(state)

    def resume(self, result, approved):
        """Continue after the user confirmed (approved=True) or rejected the pending action."""
        state = result._state
        call, args = state["pending"]["call"], state["pending"]["args"]
        name = call["function"]["name"]
        start = time.time()
        if approved:
            output = tools.execute(state["ctx"], name, args)
        else:
            output = "The user REJECTED this action. Nothing was changed. Do not retry it; tell the user."
        state["trace"].add("confirmation", tool=name, arguments=args, approved=approved)
        state["trace"].add("tool", tool=name, effect=tools.WRITE, arguments=args, output=output[:4000],
                           duration_s=round(time.time() - start, 3))
        state["messages"].append(self._tool_message(call, output))
        state["pending"] = None
        if not approved or output.startswith("ERROR"):
            self._cancel_queued_writes(state)
        return self._loop(state)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _tool_message(call, output):
        return {"role": "tool", "tool_call_id": call.get("id", "call"), "name": call["function"]["name"],
                "content": output}

    def _result(self, state, answer, status):
        ctx = state["ctx"]
        if status != "needs_confirmation" and self.memory_store:
            try:  # level 3: learn durable preferences from this exchange
                usage = self.memory_store.update(state["question"], answer)
                state["trace"].add("llm", purpose=usage["purpose"], prompt_tokens=usage["prompt_tokens"],
                                   completion_tokens=usage["completion_tokens"],
                                   duration_s=round(usage["latency_s"], 2), output=usage["output"], tool_calls=[])
            except llm.LLMError as exc:
                state["trace"].add("stop", reason=f"memory update failed: {exc}")
        return Result(
            answer=answer,
            status=status,
            trace=state["trace"].finish(answer, status) if status != "needs_confirmation" else state["trace"].data,
            sources=dict(ctx.sources),
            pending=state["pending"] and {k: v for k, v in state["pending"].items() if k != "call"},
            retrieved_ids=ctx.searches[0][1] if ctx.searches else [],
            _state=state,
        )

    def _run_tool_calls(self, state):
        """Run queued tool calls. Returns True if we must pause for a confirmation."""
        ctx, trace = state["ctx"], state["trace"]
        while state["queue"]:
            call = state["queue"].pop(0)
            name = call["function"]["name"]
            start = time.time()
            try:
                tool, args = tools.prepare_call(name, call["function"].get("arguments"))
            except ValueError as exc:  # bad tool name or bad arguments -> tell the model
                output = f"ERROR: {exc}"
                trace.add("tool", tool=name, effect="invalid", arguments=call["function"].get("arguments"),
                          output=output, duration_s=round(time.time() - start, 3))
                state["messages"].append(self._tool_message(call, output))
                continue
            if tool["effect"] == tools.WRITE and state.get("defer_writes"):
                # "Look before you act": an action is never run in the same step as the read/compute tools
                # that inform it (e.g. compare first, then decide). The model sees the results, then decides.
                output = ("NOT RUN YET (this is not an error and nothing was rejected): an application is never sent "
                          "in the same step as a search or a comparison. Read their results above, then call "
                          "send_application again if it is still what the student asked.")
                trace.add("tool", tool=name, effect=tools.WRITE, arguments=args, output=output, duration_s=0)
                state["messages"].append(self._tool_message(call, output))
                continue
            if tool["effect"] == tools.WRITE:
                try:
                    args, preview = tools.precheck_write(ctx, name, args)  # business rules, checked by code
                except (tools.RuleError, ValueError) as exc:
                    self._log_inner_llm_calls(state)
                    output = f"ERROR: {exc}"
                    trace.add("tool", tool=name, effect=tools.WRITE, arguments=args, output=output,
                              duration_s=round(time.time() - start, 3))
                    state["messages"].append(self._tool_message(call, output))
                    self._cancel_queued_writes(state)  # all-or-nothing: no half-done batch
                    continue
                self._log_inner_llm_calls(state)  # the letter may have been written automatically
                state["pending"] = {"tool": name, "arguments": args, "preview": preview, "call": call, "args": args}
                return True
            output = tools.execute(ctx, name, args)
            self._log_inner_llm_calls(state)  # e.g. the LLM call that writes a cover letter
            trace.add("tool", tool=name, effect=tool["effect"], arguments=args, output=output[:4000],
                      duration_s=round(time.time() - start, 3))
            state["messages"].append(self._tool_message(call, output))
        return False

    def _cancel_queued_writes(self, state):
        """If one write of a batch fails or is rejected, the other writes of the same batch are
        cancelled too (the student must review each application again)."""
        keep = []
        for call in state["queue"]:
            if tools.TOOLS.get(call["function"]["name"], {}).get("effect") == tools.WRITE:
                output = "CANCELLED: an earlier action of the same request failed or was rejected."
                state["trace"].add("tool", tool=call["function"]["name"], effect=tools.WRITE,
                                   arguments=call["function"].get("arguments"), output=output, duration_s=0)
                state["messages"].append(self._tool_message(call, output))
            else:
                keep.append(call)
        state["queue"] = keep

    @staticmethod
    def _log_inner_llm_calls(state):
        for usage in state["ctx"].inner_llm_calls:
            state["trace"].add("llm", purpose=usage["purpose"], prompt_tokens=usage["prompt_tokens"],
                               completion_tokens=usage["completion_tokens"], duration_s=round(usage["latency_s"], 2),
                               output=usage.get("output", ""), tool_calls=[])
        state["ctx"].inner_llm_calls.clear()

    def _loop(self, state):
        trace, messages = state["trace"], state["messages"]
        try:
            if self._run_tool_calls(state):  # leftovers from before a confirmation
                return self._result(state, "Please confirm or reject the proposed action.", "needs_confirmation")
            while True:
                totals = trace.totals()
                if totals["llm_calls"] >= config.MAX_STEPS:
                    trace.add("stop", reason=f"max steps ({config.MAX_STEPS}) reached")
                    return self._result(state, "I could not finish this request within the step limit.", "max_steps")
                if totals["total_tokens"] >= config.MAX_TOKENS_PER_REQUEST:
                    trace.add("stop", reason="token budget reached")
                    return self._result(state, "I stopped: the token budget for this request is used up.",
                                        "token_budget")
                out = _llm_step(trace, messages, tools.openai_tool_specs(), seed=self.seed)
                calls = out["tool_calls"] or _parse_text_tool_call(out["content"])
                if not calls:
                    nudge = _nudge_for(state, out["content"])
                    if nudge:
                        # The model announced an action, or claimed one was done, without the tool. One reminder.
                        state["nudged"] = True
                        trace.add("nudge", reason=nudge[:80])
                        messages.append({"role": "assistant", "content": out["content"]})
                        messages.append({"role": "user", "content": nudge})
                        continue
                    return self._result(state, out["content"].strip(), "done")
                messages.append({"role": "assistant", "content": out["content"] or "",
                                 "tool_calls": [{"id": c.get("id", f"call_{i}"), "type": "function",
                                                 "function": c["function"]} for i, c in enumerate(calls)]})
                state["queue"] = list(calls)
                # Look before you act: a write is deferred if the same batch also asks for information that
                # may change the decision (search, compare...). draft_cover_letter only prepares the write.
                names = [c["function"]["name"] for c in calls]
                has_write = any(tools.TOOLS.get(n, {}).get("effect") == tools.WRITE for n in names)
                informs = [n for n in names if n in tools.TOOLS and tools.TOOLS[n]["effect"] != tools.WRITE
                           and n != "draft_cover_letter"]
                state["defer_writes"] = has_write and bool(informs)
                if self._run_tool_calls(state):
                    return self._result(state, "Please confirm or reject the proposed action.",
                                        "needs_confirmation")
        except llm.LLMError as exc:
            return self._result(state, f"Error: {exc}", "error")


def build(level, store=None, memory_store=None, seed=0):
    """Factory used by the app and by eval.py.
    store = ApplicationStore (levels 2-3), memory_store = MemoryStore (level 3 only)."""
    if level == 0:
        return LLMOnly(seed=seed)
    if level == 1:
        return RAG(seed=seed)
    if level == 2:
        return Agent(2, store=store, seed=seed)
    if level == 3:
        return Agent(3, store=store, memory_store=memory_store, seed=seed)
    raise ValueError(f"unknown level {level}")
