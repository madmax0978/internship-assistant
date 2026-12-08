"""Streamlit interface.   Run:  streamlit run app.py

Shows: the answer, the cited sources, the level chosen (0-3), the cost (tokens, latency),
the full trace of each request, a Confirm / Reject box before any application is sent,
and (level 3) the long-term memory, which the student can read and erase.
"""
import json

import pandas as pd
import streamlit as st

from internship import assistant, config, state
from internship.memory import MemoryStore
from internship.state import ApplicationStore
from internship.tracing import save_jsonl

APPLICATIONS_FILE = config.STATE_DIR / "applications.json"
MEMORY_FILE = config.STATE_DIR / "memory.json"
APP_TRACES = config.TRACES_DIR / "app_traces.jsonl"

st.set_page_config(page_title="Internship Assistant", page_icon="🎓", layout="wide")


# ------------------------------------------------------------------ state
def get_store():
    if not APPLICATIONS_FILE.exists():
        ApplicationStore.fresh_copy(config.INITIAL_APPLICATIONS, APPLICATIONS_FILE)
    return ApplicationStore(APPLICATIONS_FILE)


if "chat" not in st.session_state:
    st.session_state.chat = []  # list of {"role", "content", "result"}
    st.session_state.pending = None  # (bot, result) waiting for confirmation

store = get_store()
memory = MemoryStore(MEMORY_FILE)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🎓 Internship Assistant")
    level = st.radio("Level", list(assistant.LEVELS), format_func=lambda n: f"{n} · {assistant.LEVELS[n]}", index=2)
    st.caption(f"Model `{config.CHAT_MODEL}` · embeddings `{config.EMBED_MODEL}` · "
               f"max {config.MAX_STEPS} steps / {config.MAX_TOKENS_PER_REQUEST} tokens per request · today {config.TODAY}")
    col1, col2 = st.columns(2)
    if col1.button("🗑️ New session", help="Start a new conversation (level 3 keeps its long-term memory)"):
        st.session_state.chat, st.session_state.pending = [], None
        st.rerun()
    if col2.button("♻️ Reset data", help="Restore the initial applications and erase the memory"):
        ApplicationStore.fresh_copy(config.INITIAL_APPLICATIONS, APPLICATIONS_FILE)
        memory.clear()
        st.session_state.chat, st.session_state.pending = [], None
        st.rerun()

    with st.expander("👤 Student profile (CV)"):
        st.json(state.load_profile())
    st.subheader("📨 Applications sent")
    st.dataframe(pd.DataFrame([{k: a[k] for k in ("offer_id", "company", "sent_on")} for a in store.load()]),
                 hide_index=True, width="stretch")
    if level == 3:
        st.subheader("🧠 Long-term memory")
        st.json({k: v for k, v in memory.load().items() if v not in (None, [], "")} or {"memory": "empty"})
        if st.button("Erase memory"):
            memory.clear()
            st.rerun()


# ------------------------------------------------------------------ helpers
def show_details(result):
    """Cost line + sources + trace, under each answer."""
    totals = result.trace.get("totals") or {}
    st.caption(f"Level {result.trace['level']} · {totals.get('total_tokens', 0)} tokens · "
               f"{totals.get('latency_s', 0)} s · {totals.get('llm_calls', 0)} LLM calls · "
               f"{totals.get('tool_calls', 0)} tool calls · status `{result.status}`")
    if result.sources:
        cited = result.cited
        with st.expander(f"📚 Sources ({len(cited)} cited / {len(result.sources)} retrieved)"):
            for label, chunk in result.sources.items():
                mark = "✅ cited" if label in cited else "not cited"
                st.markdown(f"**[{label}] {chunk.label}** — {mark}")
                st.text(chunk.text[:1200])
    with st.expander("🔎 Trace (steps, tools, arguments, tokens, duration)"):
        rows = []
        for s in result.trace["steps"]:
            rows.append({
                "step": s["step"], "type": s["type"],
                "tool": s.get("tool") or s.get("retriever") or s.get("purpose") or "",
                "arguments / query": json.dumps(s.get("arguments", s.get("query", s.get("tool_calls", ""))),
                                                ensure_ascii=False)[:200],
                "output": str(s.get("output", s.get("results", s.get("approved", s.get("reason", "")))))[:300],
                "tokens": s.get("prompt_tokens", 0) + s.get("completion_tokens", 0),
                "duration_s": s.get("duration_s"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.json(result.trace, expanded=False)


def finish(result):
    st.session_state.chat.append({"role": "assistant", "content": result.answer, "result": result})
    if result.status != "needs_confirmation":
        save_jsonl(result.trace, APP_TRACES)


def history():
    return [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat
            if m.get("result") is None or m["result"].status != "needs_confirmation"]


# ------------------------------------------------------------------ main area
chat_tab, offers_tab, results_tab = st.tabs(["💬 Assistant", "📋 Offers", "📊 Evaluation results"])

with chat_tab:
    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("result") is not None:
                show_details(message["result"])

    if st.session_state.pending:
        bot, result = st.session_state.pending
        pending = result.pending
        with st.container(border=True):
            st.warning("⚠️ The assistant wants to **send an application**. This cannot be undone. "
                       "Please check the offer and the letter, then confirm or reject.")
            st.markdown(f"**Offer:** {pending['preview'].get('offer', pending['arguments'].get('offer_id'))}")
            st.text_area("Cover letter that will be sent", pending["preview"].get("cover_letter", ""), height=260,
                         disabled=True)
            col1, col2 = st.columns(2)
            decision = None
            if col1.button("✅ Confirm and send", type="primary", width="stretch"):
                decision = True
            if col2.button("❌ Reject", width="stretch"):
                decision = False
            if decision is not None:
                with st.spinner("Continuing..."):
                    new_result = bot.resume(result, approved=decision)
                st.session_state.pending = (bot, new_result) if new_result.status == "needs_confirmation" else None
                finish(new_result)
                st.rerun()

    question = st.chat_input("Posez une question sur les stages / l'alternance, ou demandez de postuler...",
                             disabled=st.session_state.pending is not None)
    if question:
        past = history()
        st.session_state.chat.append({"role": "user", "content": question})
        bot = assistant.build(level, store=store, memory_store=memory)
        with st.spinner(f"Level {level} is thinking..."):
            result = bot.ask(question, history=past)
        if result.status == "needs_confirmation":
            st.session_state.pending = (bot, result)
        finish(result)
        st.rerun()

with offers_tab:
    st.caption("Fictional offers (invented companies) used by the search_offers tool, so the evaluation is reproducible.")
    st.dataframe(pd.DataFrame([{k: o[k] for k in ("id", "title", "company", "city", "contract", "duration_months",
                                                   "monthly_pay_eur", "deadline")} for o in state.load_offers()]),
                 hide_index=True, width="stretch")

with results_tab:
    for name in ("results_table.md", "retrieval_ablation.md"):
        path = config.RESULTS_DIR / name
        if path.exists():
            st.markdown(path.read_text())
    if not (config.RESULTS_DIR / "results_table.md").exists():
        st.info("No results yet. Run `python eval.py` to produce results/results_table.md.")
