"""One chat client for the cluster's vLLM server (default) or local Ollama.

Both serve an OpenAI-compatible API, so only the base URL and model name change.
  LLM_BACKEND=cluster  -> http://localhost:8000/v1   (default; vLLM on the same GPU box)
  LLM_BACKEND=ollama   -> http://localhost:11434/v1  (local Mac)

On the cluster, other model families (the D3 debaters) run as their own vLLM servers on
other ports; chat_messages(model=...) routes to the right one (see CLUSTER_MODELS).
"""
import itertools
import os
import threading

from openai import OpenAI

BACKENDS = {
    "cluster": {"base_url": "http://localhost:8000/v1", "model": "qwen3-8b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "qwen3:8b"},
}

# Served model name -> port of its vLLM server (scripts/serve_cluster.sh ... <port>).
CLUSTER_MODELS = {"qwen3-8b": 8000, "llama-3.1-8b": 8001, "gemma-3-12b": 8002,
                  # Qwen3-4B base and its memory-writer LoRA adapter share one server.
                  "qwen3-4b": 8003, "qwen3-4b-memwriter": 8003}

_name = os.environ.get("LLM_BACKEND", "cluster")
_backend = BACKENDS[_name]
_client = OpenAI(base_url=_backend["base_url"], api_key="not-needed")
_clients = {}

# Several vLLM servers can serve the default model: QWEN_PORTS=8000,8004 spreads requests over
# them round-robin. Default: the one server on 8000. Set it only to ports that are running.
_qwen_ports = itertools.cycle(int(p) for p in os.environ.get("QWEN_PORTS", "8000").split(","))
_qwen_lock = threading.Lock()


def _port_client(port: int) -> OpenAI:
    if port not in _clients:
        _clients[port] = OpenAI(base_url=f"http://localhost:{port}/v1", api_key="not-needed")
    return _clients[port]


def _client_for(model: str) -> OpenAI:
    if _name != "cluster" or model not in CLUSTER_MODELS:
        return _client
    if model == _backend["model"]:
        with _qwen_lock:
            return _port_client(next(_qwen_ports))
    return _port_client(CLUSTER_MODELS[model])


def chat_messages(messages: list[dict], model: str | None = None, temperature: float = 0.0,
                  max_tokens: int = 2048, think: bool = False, seed: int | None = None) -> str:
    """Multi-turn chat. messages = [{"role": "system"|"user"|"assistant", "content": ...}, ...].
    think=True enables Qwen3's reasoning mode (slower, more tokens). seed makes sampling repeatable."""
    model = model or _backend["model"]
    if _name == "cluster":
        # enable_thinking is a Qwen3 template switch; other templates don't have it.
        extra = {"chat_template_kwargs": {"enable_thinking": think}} if model.startswith("qwen") else {}
    else:
        extra = {"think": think, "options": {"num_ctx": 16384}}

    resp = _client_for(model).chat.completions.create(
        model=model,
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
