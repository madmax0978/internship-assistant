"""Execution traces: every LLM call, retrieval, tool call and confirmation is recorded,
then saved as one JSON line per request (JSONL) for error analysis."""
import json
import time
import uuid
from datetime import datetime, timezone


class Trace:
    def __init__(self, level, question):
        self.data = {
            "run_id": uuid.uuid4().hex[:10],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": level,
            "question": question,
            "steps": [],
        }
        self._start = time.time()

    def add(self, kind, **fields):
        """kind = 'llm' | 'retrieval' | 'tool' | 'confirmation' | 'stop'"""
        step = {"step": len(self.data["steps"]) + 1, "type": kind}
        step.update(fields)
        self.data["steps"].append(step)
        return step

    def totals(self):
        llm_steps = [s for s in self.data["steps"] if s["type"] == "llm"]
        return {
            "llm_calls": len(llm_steps),
            "prompt_tokens": sum(s.get("prompt_tokens", 0) for s in llm_steps),
            "completion_tokens": sum(s.get("completion_tokens", 0) for s in llm_steps),
            "total_tokens": sum(s.get("prompt_tokens", 0) + s.get("completion_tokens", 0) for s in llm_steps),
            "tool_calls": sum(1 for s in self.data["steps"] if s["type"] == "tool"),
            # time spent by the system itself (waiting for the user to confirm is not counted)
            "latency_s": round(sum(s.get("duration_s", 0) for s in self.data["steps"]), 2),
        }

    def finish(self, answer, status):
        self.data["answer"] = answer
        self.data["status"] = status
        self.data["totals"] = self.totals()
        return self.data


def save_jsonl(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
