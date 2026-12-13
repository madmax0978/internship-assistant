"""Search engines over the chunks.

- DenseRetriever  : cosine similarity between embeddings (levels 1, 2 and 3).
- BM25Retriever   : classic keyword scoring, written by hand (no library).
- HybridRetriever : dense + BM25 merged with Reciprocal Rank Fusion.
- RerankedRetriever: hybrid top 10, then an LLM keeps and orders the relevant passages.
                     Explored in the retrieval ablation only (`python eval.py --ablation`); not used by any level.

Embeddings are cached on disk in index/ so they are computed only once.
"""
import hashlib
import json
import math
import re
from collections import Counter

import numpy as np

from internship import config, llm
from internship.corpus import load_chunks
from internship.state import fold

# nomic-embed-text expects task prefixes; bge-m3 and all-minilm do not use them.
def _prefixes(model):
    return ("search_document: ", "search_query: ") if "nomic" in model else ("", "")


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks, embed_model=None):
        self.chunks = chunks
        self.embed_model = embed_model or config.EMBED_MODEL
        self.matrix = self._load_or_build()

    def _cache_path(self):
        key = hashlib.md5(
            (self.embed_model + "".join(c.id + c.embed_text() for c in self.chunks)).encode()
        ).hexdigest()[:12]
        safe_model = re.sub(r"[^a-zA-Z0-9]+", "_", self.embed_model)
        return config.INDEX_DIR / f"{safe_model}_{key}.npy"

    def _load_or_build(self):
        path = self._cache_path()
        if path.exists():
            return np.load(path)
        print(f"[index] embedding {len(self.chunks)} chunks with {self.embed_model} (one time only)...")
        doc_prefix, _ = _prefixes(self.embed_model)
        vectors = llm.embed([doc_prefix + c.embed_text() for c in self.chunks], model=self.embed_model)
        matrix = np.array(vectors, dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
        config.INDEX_DIR.mkdir(exist_ok=True)
        np.save(path, matrix)
        return matrix

    def search(self, query, k=5):
        """Return a list of (chunk, score), best first."""
        _, query_prefix = _prefixes(self.embed_model)
        q = np.array(llm.embed([query_prefix + query], model=self.embed_model)[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = self.matrix @ q
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


STOPWORDS = set(
    # French
    "a au aux avec ce ces dans de des du elle en est et etre il ils je la le les leur lui ma mais me meme "
    "mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un "
    "une vos votre vous y d l c j n s t quel quelle quels quelles est-ce peut combien comment quand "
    # English
    "an and are as at be by can do does for from has have how i if in is it its of on or that the "
    "this to was what when where which who will with you your".split()
)


def tokenize(text):
    """Lowercase, remove accents, split into words, drop stopwords."""
    return [t for t in re.findall(r"[a-z0-9]+", fold(text)) if t not in STOPWORDS]


class BM25Retriever:
    """BM25 (Robertson et al.) implemented from scratch."""

    name = "bm25"

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.embed_text())) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query):
        terms = tokenize(query)
        out = np.zeros(len(self.chunks), dtype=np.float32)
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths)):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out[i] = s
        return out

    def search(self, query, k=5):
        scores = self.scores(query)
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


class HybridRetriever:
    """Dense + BM25, merged with Reciprocal Rank Fusion: score = sum 1/(60 + rank)."""

    name = "hybrid"

    def __init__(self, dense, bm25, depth=30, rrf_k=60):
        self.dense, self.bm25, self.depth, self.rrf_k = dense, bm25, depth, rrf_k
        self.chunks = dense.chunks

    def search(self, query, k=5):
        fused, by_id = {}, {}
        for results in (self.dense.search(query, self.depth), self.bm25.search(query, self.depth)):
            for rank, (chunk, _) in enumerate(results):
                fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[chunk.id] = chunk
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(by_id[i], fused[i]) for i in best]


class RerankedRetriever:
    """Ablation only: take the top `depth` passages of the hybrid search, then ask the LLM which ones
    really help (listwise reranking, one LLM call). Irrelevant passages are dropped, so when the
    rules do not contain the answer the agent gets nothing instead of a misleading passage."""

    name = "hybrid+rerank"

    def __init__(self, base, depth=10):
        self.base, self.depth = base, depth
        self.chunks = base.chunks
        self.last_usage = None  # tokens/latency of the last rerank call (added to the trace)

    def search(self, query, k=5):
        from internship import prompts  # local import to avoid a cycle

        candidates = [c for c, _ in self.base.search(query, self.depth)]
        passages = "\n\n".join(f"[{i + 1}] ({c.title})\n{c.text[:500]}" for i, c in enumerate(candidates))
        out = llm.chat([{"role": "system", "content": prompts.RERANK_SYSTEM},
                        {"role": "user", "content": prompts.RERANK_USER.format(question=query, passages=passages)}],
                       temperature=0, max_tokens=60)
        self.last_usage = {"purpose": "rerank", "prompt_tokens": out["prompt_tokens"],
                           "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                           "output": out["content"][:200]}
        match = re.search(r"\[[\d,\s]*\]", out["content"])
        if match is None:  # unparsable answer: fall back to the hybrid order
            return [(c, 0.0) for c in candidates[:k]]
        order = []
        for n in json.loads(match.group(0)):
            if 1 <= n <= len(candidates) and n - 1 not in order:
                order.append(n - 1)
        return [(candidates[i], 1.0 / (rank + 1)) for rank, i in enumerate(order[:k])]


_CACHE = {}


def get_retriever(kind="dense", chunk_size=None, embed_model=None):
    """Build (or reuse) a retriever. kind = 'dense' | 'bm25' | 'hybrid'."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    embed_model = embed_model or config.EMBED_MODEL
    key = (kind, chunk_size, embed_model)
    if key not in _CACHE:
        chunks = load_chunks(config.CORPUS_DIR, chunk_size)
        if kind == "dense":
            _CACHE[key] = DenseRetriever(chunks, embed_model)
        elif kind == "bm25":
            _CACHE[key] = BM25Retriever(chunks)
        elif kind == "hybrid":
            _CACHE[key] = HybridRetriever(
                get_retriever("dense", chunk_size, embed_model), get_retriever("bm25", chunk_size, embed_model)
            )
        elif kind == "rerank":
            _CACHE[key] = RerankedRetriever(get_retriever("hybrid", chunk_size, embed_model))
        else:
            raise ValueError(f"unknown retriever {kind}")
    return _CACHE[key]


if __name__ == "__main__":
    # python -m internship.retrieval "durée maximale d'un stage"
    import sys

    query = " ".join(sys.argv[1:]) or "Quelle est la durée maximale d'un stage ?"
    for kind in ("dense", "bm25", "hybrid", "rerank"):
        print(f"\n== {kind}")
        for chunk, score in get_retriever(kind).search(query, 5):
            print(f"{score:.3f}  {chunk.label}")
    print(json.dumps({"chunks": len(get_retriever('bm25').chunks)}))
