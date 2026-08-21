import os
import sys
import json
import random
import types
import importlib.machinery
from pathlib import Path
from typing import Dict, List

# The PyTorch build in the pi6 environment does not support the
# expandable_segments allocator option, so do not set it here.

import torch
import torch.nn as nn


# =========================================================
# DUMMY BITSANDBYTES STUB
# =========================================================
# This preserves the workaround from the actual training
# environment. This is NOT QLoRA or 4-bit training.
# =========================================================

def install_dummy_bitsandbytes():
    if "bitsandbytes" in sys.modules:
        return

    bnb = types.ModuleType("bitsandbytes")
    bnb.__spec__ = importlib.machinery.ModuleSpec(
        "bitsandbytes",
        loader=None,
    )
    bnb.__package__ = "bitsandbytes"
    bnb.__version__ = "0.0.0-dummy"

    bnb_nn = types.ModuleType("bitsandbytes.nn")
    bnb_nn.__spec__ = importlib.machinery.ModuleSpec(
        "bitsandbytes.nn",
        loader=None,
    )
    bnb_nn.__package__ = "bitsandbytes"

    bnb_optim = types.ModuleType("bitsandbytes.optim")
    bnb_optim.__spec__ = importlib.machinery.ModuleSpec(
        "bitsandbytes.optim",
        loader=None,
    )
    bnb_optim.__package__ = "bitsandbytes"

    bnb_functional = types.ModuleType("bitsandbytes.functional")
    bnb_functional.__spec__ = importlib.machinery.ModuleSpec(
        "bitsandbytes.functional",
        loader=None,
    )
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

from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


# =========================================================
# PATHS
# =========================================================

# Workspace containing this script:
# C:\Users\Others\Desktop\reclaif
WORKSPACE_DIR = Path(__file__).resolve().parent

# Authoritative data-generation and training-code directory.
ACTUAL_CODE_DIR = WORKSPACE_DIR / "git_folder" / "RLHF-BTP"

MODEL_NAME_OR_PATH = "mistralai/Mistral-7B-Instruct-v0.3"

# Always use the authoritative SFT dataset.
TRAIN_JSONL = ACTUAL_CODE_DIR / "beauty_sft_train3.jsonl"

# CHANGED: never overwrite the previous, broken adapter.
OUTPUT_DIR = WORKSPACE_DIR / "mistral_beauty_sft_out4"

TRAIN_ON_SPLIT = "train"

# Run the complete tokenization/supervision audit and exit before
# loading Mistral or starting training. Change to False only after
# reviewing a successful audit and choosing suitable training hardware.
AUDIT_ONLY = False


# =========================================================
# SEQUENCE-LENGTH SETTINGS
# =========================================================

# CHANGED
#
# Measured maximum complete example:
#   prompt + full Gemma response + chat markers = 4726 tokens
#
# 5120 therefore preserves every current example.
MAX_SEQ_LENGTH = 5120

# NEW: fail instead of silently truncating.
REQUIRE_COMPLETE_EXAMPLES = True

# NEW: the actual responses contain at least approximately
# 306 response tokens. This catches masking bugs.
MIN_ASSISTANT_TOKENS = 32


# =========================================================
# TRAINING SETTINGS
# =========================================================

SEED = 42

PER_DEVICE_TRAIN_BATCH_SIZE = 1

# Effective batch size:
# 1 * 16 = 16 examples
GRADIENT_ACCUMULATION_STEPS = 16

LEARNING_RATE = 2e-4
NUM_TRAIN_EPOCHS = 2
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01

LOGGING_STEPS = 10
SAVE_STEPS = 5
SAVE_TOTAL_LIMIT = 2

GRADIENT_CHECKPOINTING = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32


# =========================================================
# LORA SETTINGS
# =========================================================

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
# DATA VALIDATION
# =========================================================

def has_valid_messages(example):
    messages = example.get("messages")

    if not isinstance(messages, list):
        return False

    if len(messages) != 2:
        return False

    if messages[0].get("role") != "user":
        return False

    if messages[1].get("role") != "assistant":
        return False

    for message in messages:
        if not isinstance(message, dict):
            return False

        content = message.get("content")

        if not isinstance(content, str):
            return False

        if not content.strip():
            return False

    return True


def keep_requested_split(example):
    if TRAIN_ON_SPLIT is None:
        return True

    return example.get("split") == TRAIN_ON_SPLIT


# =========================================================
# TOKENIZATION
# =========================================================

def tokenize_complete_example(
    example: Dict,
    tokenizer,
) -> Dict[str, List[int]]:
    """
    Tokenize a complete user/assistant conversation.

    The user prompt is masked with -100 so that SFT loss is
    calculated only on the complete Gemma assistant response.

    Nothing is truncated. An oversized example raises an error.
    """

    messages = example["messages"]

    # Complete training conversation:
    #
    # <s>[INST] user prompt [/INST] Gemma response </s>
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    # User prompt plus assistant-generation marker:
    #
    # <s>[INST] user prompt [/INST]
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )

    # NEW: tokenize without truncation.
    full_tokens = tokenizer(
        full_text,
        truncation=False,
        padding=False,
        add_special_tokens=False,
    )

    prompt_tokens = tokenizer(
        prompt_text,
        truncation=False,
        padding=False,
        add_special_tokens=False,
    )

    input_ids = full_tokens["input_ids"]
    attention_mask = full_tokens["attention_mask"]
    prompt_ids = prompt_tokens["input_ids"]

    query_id = example.get("query_id", "unknown")

    # NEW: the prompt rendering must be an exact prefix of
    # the complete conversation.
    if input_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"Chat-template prefix mismatch for query_id={query_id}. "
            "Cannot safely determine the assistant-token boundary."
        )

    full_length = len(input_ids)
    prompt_length = len(prompt_ids)
    assistant_length = full_length - prompt_length

    # NEW: never silently truncate.
    if full_length > MAX_SEQ_LENGTH:
        message = (
            f"query_id={query_id} requires {full_length} tokens, "
            f"which exceeds MAX_SEQ_LENGTH={MAX_SEQ_LENGTH}."
        )

        if REQUIRE_COMPLETE_EXAMPLES:
            raise ValueError(message)

        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "full_token_count": full_length,
            "prompt_token_count": prompt_length,
            "assistant_token_count": assistant_length,
            "valid_for_training": False,
        }

    # NEW: catch the original supervision-loss bug.
    if assistant_length < MIN_ASSISTANT_TOKENS:
        raise ValueError(
            f"query_id={query_id} retains only "
            f"{assistant_length} assistant tokens. "
            f"Expected at least {MIN_ASSISTANT_TOKENS}."
        )

    labels = [-100] * prompt_length
    labels.extend(input_ids[prompt_length:])

    if len(labels) != len(input_ids):
        raise ValueError(
            f"Label/input length mismatch for query_id={query_id}: "
            f"{len(labels)} labels vs {len(input_ids)} input tokens."
        )

    actual_assistant_labels = sum(
        token_id != -100
        for token_id in labels
    )

    if actual_assistant_labels != assistant_length:
        raise ValueError(
            f"Assistant-mask mismatch for query_id={query_id}: "
            f"expected {assistant_length}, got "
            f"{actual_assistant_labels}."
        )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,

        # Temporarily retained for the audit.
        "full_token_count": full_length,
        "prompt_token_count": prompt_length,
        "assistant_token_count": assistant_length,
        "valid_for_training": True,
    }


# =========================================================
# AUDIT HELPERS
# =========================================================

def percentile(values: List[int], fraction: float) -> int:
    ordered = sorted(values)

    index = int((len(ordered) - 1) * fraction)
    index = max(0, min(index, len(ordered) - 1))

    return ordered[index]


def print_token_statistics(dataset: Dataset):
    full_lengths = dataset["full_token_count"]
    prompt_lengths = dataset["prompt_token_count"]
    assistant_lengths = dataset["assistant_token_count"]

    print("\n========================================")
    print("TOKENIZATION AUDIT")
    print("========================================")

    print(f"Rows: {len(dataset)}")
    print(f"MAX_SEQ_LENGTH: {MAX_SEQ_LENGTH}")

    print("\nFull conversation lengths:")
    print(f"  Minimum: {min(full_lengths)}")
    print(f"  Median : {percentile(full_lengths, 0.50)}")
    print(f"  P90    : {percentile(full_lengths, 0.90)}")
    print(f"  P95    : {percentile(full_lengths, 0.95)}")
    print(f"  P99    : {percentile(full_lengths, 0.99)}")
    print(f"  Maximum: {max(full_lengths)}")

    print("\nPrompt lengths:")
    print(f"  Minimum: {min(prompt_lengths)}")
    print(f"  Median : {percentile(prompt_lengths, 0.50)}")
    print(f"  P90    : {percentile(prompt_lengths, 0.90)}")
    print(f"  Maximum: {max(prompt_lengths)}")

    print("\nAssistant response lengths:")
    print(f"  Minimum: {min(assistant_lengths)}")
    print(f"  Median : {percentile(assistant_lengths, 0.50)}")
    print(f"  P90    : {percentile(assistant_lengths, 0.90)}")
    print(f"  Maximum: {max(assistant_lengths)}")

    zero_assistant_rows = sum(
        length == 0
        for length in assistant_lengths
    )

    oversized_rows = sum(
        length > MAX_SEQ_LENGTH
        for length in full_lengths
    )

    print(f"\nRows with zero assistant tokens: {zero_assistant_rows}")
    print(f"Rows exceeding sequence limit: {oversized_rows}")

    if zero_assistant_rows != 0:
        raise RuntimeError(
            "Tokenization audit failed: some examples have "
            "zero assistant tokens."
        )

    if oversized_rows != 0:
        raise RuntimeError(
            "Tokenization audit failed: some complete examples "
            "exceed MAX_SEQ_LENGTH."
        )

    print("\nAudit passed: every complete Gemma response is retained.")
    print("========================================\n")


# =========================================================
# MAIN
# =========================================================

def main():
    set_seed(SEED)
    random.seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not TRAIN_JSONL.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_JSONL}"
        )

    print(f"Training data: {TRAIN_JSONL}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Device: {DEVICE}")

    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            "Initial allocated GPU memory:",
            round(torch.cuda.memory_allocated() / 1024**3, 3),
            "GB",
        )

    # -----------------------------------------------------
    # Load and validate dataset
    # -----------------------------------------------------

    dataset = load_dataset(
        "json",
        data_files=str(TRAIN_JSONL),
        split="train",
    )

    if (
        TRAIN_ON_SPLIT is not None
        and "split" in dataset.column_names
    ):
        dataset = dataset.filter(
            keep_requested_split,
            desc=f"Keeping split={TRAIN_ON_SPLIT}",
        )

    dataset = dataset.filter(
        has_valid_messages,
        desc="Validating message structure",
    )

    if len(dataset) == 0:
        raise ValueError(
            "No valid training rows found after filtering."
        )

    print(f"Training rows after filtering: {len(dataset)}")

    # -----------------------------------------------------
    # Tokenizer
    # -----------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME_OR_PATH,
        use_fast=False,
        trust_remote_code=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    if tokenizer.chat_template is None:
        raise ValueError(
            "Tokenizer has no chat template."
        )

    # -----------------------------------------------------
    # Tokenize without truncation
    # -----------------------------------------------------

    original_columns = dataset.column_names

    dataset = dataset.map(
        lambda example: tokenize_complete_example(
            example,
            tokenizer,
        ),
        remove_columns=original_columns,
        desc="Tokenizing complete SFT conversations",
        load_from_cache_file=False,
    )

    # -----------------------------------------------------
    # Mandatory supervision audit
    # -----------------------------------------------------

    print_token_statistics(dataset)

    if AUDIT_ONLY:
        print("AUDIT_ONLY=True: tokenization passed; training was not started.")
        return

    # Remove audit-only columns before Trainer.
    dataset = dataset.remove_columns([
        "full_token_count",
        "prompt_token_count",
        "assistant_token_count",
        "valid_for_training",
    ])

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    print("Loading Mistral base model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME_OR_PATH,
        torch_dtype=DTYPE,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    model_max_positions = getattr(
        model.config,
        "max_position_embeddings",
        None,
    )

    print(
        "Model max_position_embeddings:",
        model_max_positions,
    )

    if (
        model_max_positions is not None
        and MAX_SEQ_LENGTH > model_max_positions
    ):
        raise ValueError(
            f"MAX_SEQ_LENGTH={MAX_SEQ_LENGTH} exceeds the "
            f"model context limit={model_max_positions}."
        )

    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    # -----------------------------------------------------
    # Apply LoRA
    # -----------------------------------------------------

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    model = get_peft_model(
        model,
        peft_config,
    )

    # Preserve the behavior of the original training script.
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)

    model.print_trainable_parameters()

    # -----------------------------------------------------
    # Dynamic-padding collator
    # -----------------------------------------------------

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if DEVICE == "cuda" else None,
    )

    # -----------------------------------------------------
    # Training arguments
    # -----------------------------------------------------

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),

        per_device_train_batch_size=(
            PER_DEVICE_TRAIN_BATCH_SIZE
        ),

        gradient_accumulation_steps=(
            GRADIENT_ACCUMULATION_STEPS
        ),

        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,

        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,

        fp16=(DEVICE == "cuda"),
        bf16=False,

        gradient_checkpointing=GRADIENT_CHECKPOINTING,

        lr_scheduler_type="cosine",
        optim="adamw_torch",

        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,

        seed=SEED,
        data_seed=SEED,
    )

    # -----------------------------------------------------
    # Trainer
    # -----------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("\nStarting full-response SFT...")
    print(
        "WARNING: MAX_SEQ_LENGTH=5120 is likely too large "
        "for a 16 GB Quadro P5000 using FP16 LoRA."
    )

    #trainer.train() replaced this by below code:

    ###

    resume_checkpoint = OUTPUT_DIR / "checkpoint-50"

    if not resume_checkpoint.exists():
        raise FileNotFoundError(
            f"Resume checkpoint not found: {resume_checkpoint}"
        )

    print(f"Resuming training from: {resume_checkpoint}")

    trainer.train(
        resume_from_checkpoint=str(resume_checkpoint)
    )

    ###

    # -----------------------------------------------------
    # Save new adapter
    # -----------------------------------------------------

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"Training rows used: {len(dataset)}")
    print(
        "Saved complete-response LoRA adapter to:",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()
