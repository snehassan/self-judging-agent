"""Token counting for memory budgets.

Uses the Qwen tokenizer when it's available (on the cluster), so budgets are real
tokens. Elsewhere it falls back to ~4 characters per token. Every design is measured
with the same counter, so comparisons stay fair either way.
"""
import os
from functools import lru_cache

TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", "/local/tmp/c_snehah/qwen3-8b-awq")


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    except Exception:
        return None


def count_tokens(text: str) -> int:
    tok = _tokenizer()
    if tok is None:
        return max(1, len(text) // 4)
    return len(tok.encode(text, add_special_tokens=False))


def tokenizer_name() -> str:
    return TOKENIZER_PATH if _tokenizer() is not None else "approx: chars/4"
