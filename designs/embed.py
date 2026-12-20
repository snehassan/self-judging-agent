"""Dense (embedding) ranking for the archive search.

Embeddings come from a vLLM server running an embedding model behind the OpenAI-compatible
/v1/embeddings endpoint (scripts/serve_cluster.sh with an embedding model):
  EMBED_PORT    server port (default 8006)
  EMBED_MODEL   served model name (default "embed")
  EMBED_TRUNCATE  tokens kept per text (default 1024)
  EMBED_QUERY   prefix put before queries only, as the embedding model expects
                (default: Qwen3-Embedding's retrieval instruction)
Every text is embedded once per process and cached, so each archived turn costs one
embedding however many questions search it. Embedding calls are not LLM calls and are not
counted in a design's cost.
"""
import os
import threading

import numpy as np

PORT = int(os.environ.get("EMBED_PORT", "8006"))
MODEL = os.environ.get("EMBED_MODEL", "embed")
QUERY_PREFIX = os.environ.get(
    "EMBED_QUERY",
    "Instruct: Given a question about an earlier conversation, retrieve the messages that answer it\nQuery: ")
TRUNCATE = int(os.environ.get("EMBED_TRUNCATE", "1024"))  # tokens per text; long messages are cut
BATCH = 64

_cache: dict[str, np.ndarray] = {}
_lock = threading.Lock()
_client = None


def _embed_remote(texts: list[str]) -> list[list[float]]:
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI(base_url=f"http://localhost:{PORT}/v1", api_key="not-needed")
    resp = _client.embeddings.create(model=MODEL, input=texts,
                                     extra_body={"truncate_prompt_tokens": TRUNCATE})
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


def embed(texts: list[str]) -> list[np.ndarray]:
    """Unit-length vectors for texts, cached. Tests replace _embed_remote."""
    with _lock:
        missing = [t for t in dict.fromkeys(texts) if t not in _cache]
    for i in range(0, len(missing), BATCH):
        batch = missing[i:i + BATCH]
        for t, v in zip(batch, _embed_remote(batch)):
            v = np.asarray(v, dtype=np.float32)
            with _lock:
                _cache[t] = v / (np.linalg.norm(v) or 1.0)
    with _lock:
        return [_cache[t] for t in texts]


def dense_rank(query: str, docs: list[str]) -> list[int]:
    """Every document's index, most similar to the query first (ties: earlier first)."""
    if not docs or not query.strip():
        return []
    q = embed([QUERY_PREFIX + query])[0]
    scores = np.stack(embed(docs)) @ q
    return sorted(range(len(docs)), key=lambda i: (-float(scores[i]), i))
