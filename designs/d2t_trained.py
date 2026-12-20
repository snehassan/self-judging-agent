"""D2t: D2r with the memory writer (propose + prune) replaced by a small fine-tuned model.

The writer is Qwen3-4B with a LoRA adapter trained by train/sft_lora.py on teacher
examples from the TRAINING sessions only (s1-s3); evaluate it on the held-out sessions:
    python -m bench.evaluate d2r4b d2t --sessions s4_offsite s5_churn_ml
D2r-4b is the same small model WITHOUT the adapter, so D2t vs D2r-4b shows what training
added, and D2t vs D2r (Qwen3-8B writer, prompts only) shows how close a trained small model
gets. The judge is unchanged (Qwen3-8B, D2s strict prompt) in all three.
"""
from designs.d2_judged_store import MEMORY_SYSTEM
from designs.d2r_reasons import PROPOSE_PROMPT_R, PRUNE_PROMPT_R, ReasonsJudgedStoreMemory


class SmallWriterMemory(ReasonsJudgedStoreMemory):
    name = "d2r4b"
    writer = "qwen3-4b"  # served model name (llm.CLUSTER_MODELS)

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT_R.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        model=self.writer, max_tokens=800, temperature=0.0)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT_R.format(store=store, words=words), system=MEMORY_SYSTEM,
                        model=self.writer, max_tokens=int(self.store_budget * 1.2), temperature=0.0)


class TrainedWriterMemory(SmallWriterMemory):
    name = "d2t"
    writer = "qwen3-4b-memwriter"  # the LoRA adapter, served on the same vLLM server as qwen3-4b
