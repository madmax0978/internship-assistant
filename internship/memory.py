"""Long-term memory (level 3): what the assistant remembers about the student between sessions.

How it works:
1. After each request, one LLM call reads the student's message and the current memory,
   and returns the updated memory as JSON (fixed keys below). A new preference replaces the old one.
2. At the start of every new session, the memory is added to the agent's system prompt,
   and passed to the cover-letter tool.
The memory is a small JSON file that the student can read and erase in the interface.
"""
import json
import re
from pathlib import Path

from internship import llm, prompts

KEYS = {
    "target_roles": "list of jobs / fields the student is looking for, e.g. ['data science']",
    "cities": "list of cities where the student wants to work",
    "contract_type": "'internship' (stage) or 'apprenticeship' (alternance), or null",
    "max_duration_months": "maximum duration the student accepts, number or null",
    "min_duration_months": "minimum duration the student wants, number or null",
    "min_monthly_pay_eur": "minimum monthly pay the student wants, number or null",
    "languages": "extra languages the student speaks (beyond the CV)",
    "letter_signature": "how the student wants to sign cover letters, or null",
    "other": "list of other durable preferences about the student",
}
EMPTY = {k: ([] if k in ("target_roles", "cities", "languages", "other") else None) for k in KEYS}


class MemoryStore:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            return dict(EMPTY)
        return {**EMPTY, **json.loads(self.path.read_text(encoding="utf-8"))}

    def save(self, memory):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8")

    def clear(self):
        self.save(dict(EMPTY))

    def is_empty(self):
        return self.load() == EMPTY

    def as_text(self):
        memory = {k: v for k, v in self.load().items() if v not in (None, [], "")}
        return json.dumps(memory, ensure_ascii=False) if memory else "(nothing yet)"

    def update(self, user_message, assistant_answer):
        """One LLM call that updates the memory from the last exchange. Returns usage info for the trace."""
        current = self.load()
        out = llm.chat(
            [{"role": "system", "content": prompts.MEMORY_SYSTEM.format(keys=json.dumps(KEYS, indent=1))},
             {"role": "user", "content": prompts.MEMORY_USER.format(
                 memory=json.dumps(current, ensure_ascii=False), user=user_message, assistant=assistant_answer[:800])}],
            temperature=0, max_tokens=300,
        )
        match = re.search(r"\{.*\}", out["content"], re.S)
        new_memory = current
        if match:
            try:
                parsed = json.loads(match.group(0))
                new_memory = {k: parsed.get(k, current[k]) for k in KEYS}  # unknown keys are ignored
            except json.JSONDecodeError:
                pass
        self.save(new_memory)
        return {"purpose": "memory", "prompt_tokens": out["prompt_tokens"],
                "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                "output": json.dumps(new_memory, ensure_ascii=False)[:300]}
