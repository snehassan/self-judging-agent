from llm import chat

# Smoke test: LLM_BACKEND=cluster python main.py  (or leave unset for local Ollama)
print(chat("Why is the sky blue? Answer in two sentences."))
