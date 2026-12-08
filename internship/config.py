"""All settings in one place. Values come from the .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- LLM server (any OpenAI-compatible API: Ollama, Groq, OpenAI, Mistral...) ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores the key
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1:8b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "180"))

# --- RAG ---
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))  # max characters per chunk
TOP_K = int(os.getenv("TOP_K", "5"))
RETRIEVER = os.getenv("RETRIEVER", "dense")  # dense | bm25 | hybrid (chosen with `python eval.py --ablation`)

# --- Agent limits (the loop is bounded) ---
MAX_STEPS = int(os.getenv("MAX_STEPS", "10"))  # max LLM calls per request
MAX_TOKENS_PER_REQUEST = int(os.getenv("MAX_TOKENS_PER_REQUEST", "40000"))

# --- Business rules ---
# "Today" for deadlines. Fixed by default so that the evaluation is reproducible.
TODAY = os.getenv("TODAY", "2026-12-01")
MAX_INTERNSHIP_MONTHS = 6  # Code de l'éducation: 6 months max per host organisation and per school year
MIN_LETTER_CHARS = 200

# --- Paths ---
CORPUS_DIR = ROOT / "data" / "corpus"
OFFERS_FILE = ROOT / "data" / "offers.json"
PROFILE_FILE = ROOT / "data" / "profile.json"
INITIAL_APPLICATIONS = ROOT / "data" / "applications.json"
STATE_DIR = ROOT / "data" / "state"  # live state used by the app (applications + memory)
INDEX_DIR = ROOT / "index"  # cached embeddings
TRACES_DIR = ROOT / "traces"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = ROOT / "eval"
