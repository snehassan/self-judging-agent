"""One chat client for the cluster's vLLM server (default) or local Ollama.

Both serve an OpenAI-compatible API, so only the base URL and model name change.
  LLM_BACKEND=cluster  -> http://localhost:8000/v1   (default; vLLM on the same GPU box)
  LLM_BACKEND=ollama   -> http://localhost:11434/v1  (local Mac)
"""
import os

from openai import OpenAI

BACKENDS = {
    "cluster": {"base_url": "http://localhost:8000/v1", "model": "qwen3-8b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:8b"},
}

_name = os.environ.get("LLM_BACKEND", "cluster")
_backend = BACKENDS[_name]
_client = OpenAI(base_url=_backend["base_url"], api_key="not-needed")


def chat_messages(messages: list[dict], model: str | None = None, temperature: float = 0.0,
                  max_tokens: int = 2048, think: bool = False, seed: int | None = None) -> str:
    """Multi-turn chat. messages = [{"role": "system"|"user"|"assistant", "content": ...}, ...].
    think=True enables Qwen3's reasoning mode (slower, more tokens). seed makes sampling repeatable."""
    if _name == "cluster":
        extra = {"chat_template_kwargs": {"enable_thinking": think}}
    else:
        extra = {"think": think, "options": {"num_ctx": 16384}}

    resp = _client.chat.completions.create(
        model=model or _backend["model"],
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        extra_body=extra,
    )
    return resp.choices[0].message.content or ""


def chat(prompt: str, system: str | None = None, **kwargs) -> str:
    """Single-turn chat; takes the same keyword arguments as chat_messages."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    return chat_messages(messages, **kwargs)
