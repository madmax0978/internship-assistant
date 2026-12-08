"""Tiny client for any OpenAI-compatible API (Ollama by default).

We call the HTTP API directly with `requests` (no SDK), so every token and
every millisecond is visible and can be logged in the traces.
"""
import time

import requests

from internship import config


class LLMError(RuntimeError):
    pass


def _post(path, payload):
    url = config.LLM_BASE_URL.rstrip("/") + path
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=config.REQUEST_TIMEOUT)
    except requests.RequestException as exc:
        raise LLMError(f"Cannot reach the LLM server at {url}: {exc}") from exc
    if resp.status_code != 200:
        raise LLMError(f"LLM server error {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def chat(messages, tools=None, model=None, temperature=None, seed=0, max_tokens=800):
    """Send a chat request. Returns a dict:
    {content, tool_calls, prompt_tokens, completion_tokens, latency_s}
    """
    payload = {
        "model": model or config.CHAT_MODEL,
        "messages": messages,
        "temperature": config.TEMPERATURE if temperature is None else temperature,
        "seed": seed,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
    start = time.time()
    data = _post("/chat/completions", payload)
    latency = time.time() - start
    message = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    return {
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "latency_s": latency,
    }


def embed(texts, model=None, batch_size=64):
    """Return one embedding vector (list of floats) per input text."""
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        data = _post("/embeddings", {"model": model or config.EMBED_MODEL, "input": batch})
        items = sorted(data["data"], key=lambda d: d["index"])
        vectors.extend(item["embedding"] for item in items)
    return vectors
