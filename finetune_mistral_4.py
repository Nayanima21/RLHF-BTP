import os
import sys
import types
import importlib.machinery
from pathlib import Path

import torch
import torch.nn as nn

# =========================================================
# DUMMY bitsandbytes STUB
# ---------------------------------------------------------
# Your current PEFT import is failing because PEFT imports
# bitsandbytes eagerly, even though we are NOT using 4-bit
# training here.
#
# This stub lets PEFT import cleanly without changing any
# installed library versions.
# =========================================================
def install_dummy_bitsandbytes():
    if "bitsandbytes" in sys.modules:
        return

    bnb = types.ModuleType("bitsandbytes")
    bnb.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes", loader=None)
    bnb.__package__ = "bitsandbytes"
    bnb.__version__ = "0.0.0-dummy"

    bnb_nn = types.ModuleType("bitsandbytes.nn")
    bnb_nn.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes.nn", loader=None)
    bnb_nn.__package__ = "bitsandbytes"

    bnb_optim = types.ModuleType("bitsandbytes.optim")
    bnb_optim.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes.optim", loader=None)
    bnb_optim.__package__ = "bitsandbytes"

    bnb_functional = types.ModuleType("bitsandbytes.functional")
    bnb_functional.__spec__ = importlib.machinery.ModuleSpec("bitsandbytes.functional", loader=None)
    bnb_functional.__package__ = "bitsandbytes"

    class DummyLinear8bitLt(nn.Linear):
        pass

    class DummyLinear4bit(nn.Linear):
        pass

    bnb_nn.Linear8bitLt = DummyLinear8bitLt
    bnb_nn.Linear4bit = DummyLinear4bit
    bnb_nn.Params4bit = torch.nn.Parameter

    bnb.nn = bnb_nn
    bnb.optim = bnb_optim
    bnb.functional = bnb_functional

    sys.modules["bitsandbytes"] = bnb
    sys.modules["bitsandbytes.nn"] = bnb_nn
    sys.modules["bitsandbytes.optim"] = bnb_optim
    sys.modules["bitsandbytes.functional"] = bnb_functional


install_dummy_bitsandbytes()

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# =========================================================
# CONFIG
# =========================================================
MODEL_NAME_OR_PATH = r"mistralai/Mistral-7B-Instruct-v0.3"
# If you already have the model locally in HF format, replace above with:
# MODEL_NAME_OR_PATH = r"C:\Users\Others\Desktop\reclaif\mistral-7B-Instruct-v0.3"

TRAIN_JSONL = "beauty_sft_train3.jsonl"
# Replace with your actual file if different, e.g.
# TRAIN_JSONL = "beauty_sft_train3(copy).jsonl"

OUTPUT_DIR = "mistral_beauty_sft_out3"

# Keep only train rows if your JSONL contains mixed splits
TRAIN_ON_SPLIT = "train"   # set to None if not needed

# Since we are NOT using 4-bit here, keep sequence length conservative
# so it is more likely to fit on your GPU.
MAX_SEQ_LENGTH = 1024

PER_DEVICE_TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE = 2e-4
NUM_TRAIN_EPOCHS = 2
WARMUP_RATIO = 0.03
LOGGING_STEPS = 10
SAVE_STEPS = 100
SAVE_TOTAL_LIMIT = 2
WEIGHT_DECAY = 0.01
GRADIENT_CHECKPOINTING = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# LoRA config
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# =========================================================
# DATA HELPERS
# =========================================================
def has_valid_messages(example):
    msgs = example.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False

    for msg in msgs:
        if not isinstance(msg, dict):
            return False
        if "role" not in msg or "content" not in msg:
            return False
        if not isinstance(msg["content"], str):
            return False

    return msgs[-1].get("role") == "assistant"


def keep_requested_split(example):
    if TRAIN_ON_SPLIT is None:
        return True
    return example.get("split") == TRAIN_ON_SPLIT


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    print(f"Using device: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # -------------------------
    # Load dataset
    # -------------------------
    dataset = load_dataset("json", data_files=TRAIN_JSONL, split="train")

    if "split" in dataset.column_names and TRAIN_ON_SPLIT is not None:
        dataset = dataset.filter(keep_requested_split)

    dataset = dataset.filter(has_valid_messages)

    if len(dataset) == 0:
        raise ValueError("No valid training rows found after filtering.")

    print(f"Training rows after filtering: {len(dataset)}")

    # -------------------------
    # Tokenizer
    # -------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME_OR_PATH,
        use_fast=False,
        trust_remote_code=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError(
            "Tokenizer has no chat template. "
            "Use a proper HF-compatible Mistral-Instruct tokenizer/model."
        )

    # -------------------------
    # Assistant-only label masking
    # -------------------------
    def tokenize_example(example):
        messages = example["messages"]

        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        prompt_only_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )

        full_tok = tokenizer(
            full_text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
            add_special_tokens=False,
        )

        prompt_tok = tokenizer(
            prompt_only_text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding=False,
            add_special_tokens=False,
        )

        input_ids = full_tok["input_ids"]
        attention_mask = full_tok["attention_mask"]

        prompt_len = min(len(prompt_tok["input_ids"]), len(input_ids))

        labels = input_ids.copy()
        labels[:prompt_len] = [-100] * prompt_len

        # Safety: if everything got masked because of truncation, skip lossless row
        if all(x == -100 for x in labels):
            labels[-1] = input_ids[-1]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    dataset = dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )

    # -------------------------
    # Load model
    # -------------------------
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME_OR_PATH,
        torch_dtype=DTYPE,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # -------------------------
    # Apply LoRA
    # -------------------------
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    model = get_peft_model(model, peft_config)
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)  #ch

    model.print_trainable_parameters()

    # -------------------------
    # Data collator
    # -------------------------
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if DEVICE == "cuda" else None,
    )

    # -------------------------
    # Training args
    # -------------------------
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        fp16=(DEVICE == "cuda"),
        bf16=False,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        weight_decay=WEIGHT_DECAY,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    # Save adapter only
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Training rows used: {len(dataset)}")
    print(f"Saved LoRA adapter + tokenizer to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()