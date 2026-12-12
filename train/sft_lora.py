"""LoRA fine-tune of a small model as the memory writer (propose + prune).

    CUDA_VISIBLE_DEVICES=<gpu> python -m train.sft_lora \
        --base /local/tmp/c_snehah/qwen3-4b --data train/data/memwriter.jsonl \
        --out /local/tmp/c_snehah/memwriter-lora

Each example is (system, prompt) -> output, from train/make_data.py. The text is built
exactly as vLLM prompts the model (chat template, thinking off), and the loss is taken on
the output tokens only. The adapter is served by vLLM with --enable-lora (see README).
"""
import argparse
import json
import random

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def build(tokenizer, ex: dict, max_len: int) -> dict | None:
    messages = [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["prompt"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    o_ids = tokenizer(ex["output"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(o_ids) > max_len:
        return None
    return {"input_ids": p_ids + o_ids, "labels": [-100] * len(p_ids) + o_ids}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", default="train/data/memwriter.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    rows = [json.loads(line) for line in open(args.data)]
    data = [b for b in (build(tokenizer, r, args.max_len) for r in rows) if b]
    random.shuffle(data)
    print(f"{len(data)} of {len(rows)} examples fit in {args.max_len} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out + "-ckpt", num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=1, gradient_accumulation_steps=8, warmup_ratio=0.05,
            lr_scheduler_type="cosine", bf16=True, logging_steps=5, save_strategy="no",
            report_to=[], seed=args.seed, remove_unused_columns=False),
        train_dataset=data,
        data_collator=lambda b: collate(b, tokenizer.pad_token_id or 0))
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved adapter to {args.out}", flush=True)


if __name__ == "__main__":
    main()
