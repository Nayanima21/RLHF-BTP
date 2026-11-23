#!/usr/bin/env python
"""Beauty preference DPO pilot, for user's tested Windows pi7 environment.

Tested *API targets* (GPU run must still be verified on user's PC):
  torch 2.2.2+cu118, transformers 4.43.3, trl 0.11.1,
  peft 0.10.0, bitsandbytes 0.45.1 (working 4-bit CUDA backend).

One 4-bit Mistral base; independent policy (trainable) and reference
(frozen) LoRA adapters initialized from the SAME SFT checkpoint.

Usage:
    python train_beauty_dpo_fixed.py --audit-only
    python train_beauty_dpo_fixed.py --preflight-only --max-seq-tokens 7000
    python train_beauty_dpo_fixed.py --max-seq-tokens 3072 --min-kept-fraction 0 --max-examples 1 --max-steps 1 --batch-size 1 --grad-accum 1 --out-dir train_beauty_dpo_smoketest_fixed

Only a pilot: does not implement multiple iterative DPO rounds.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
PART1 = ROOT / "git_folder" / "RLHF-BTP" / "beauty_dpo_pairs2" / "beauty_dpo_pairs_train.jsonl"
PART2 = ROOT / "git_folder" / "RLHF-BTP" / "beauty_dpo_pairs_part3" / "beauty_dpo_pairs_train.jsonl"
SFT_ADAPTER = ROOT / "mistral_beauty_sft_out4" / "checkpoint-50"
DEFAULT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
POLICY_ADAPTER = "policy"  # NOT 'train': conflicts with torch.nn.Module.train
REF_ADAPTER = "reference"

# Exact suffix in the user's A/B preference generation script.
STRICT_EXTRA = """

Important:
- Return compact JSON only.
- Copy product_id values exactly from the candidate list.
- Do not shorten, modify, invent, or complete product_id values.
- Every candidate product_id must appear exactly once.
- The output is invalid if even one product_id character is wrong.
"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--pairs", nargs="+", type=Path, default=[PART1, PART2])
    p.add_argument("--base-model", default=DEFAULT_MODEL)
    p.add_argument("--sft-adapter", type=Path, default=SFT_ADAPTER)
    p.add_argument("--out-dir", type=Path, default=ROOT / "train_beauty_dpo_out")
    p.add_argument("--audit-only", action="store_true", help="Check pairs without importing ML libraries")
    p.add_argument("--preflight-only", action="store_true", help="Audit token lengths without loading Mistral weights")
    p.add_argument("--max-examples", type=int, default=0, help="0 = all eligible; otherwise selected after seeded shuffle")
    p.add_argument("--pick-longest", action="store_true", help="For GPU smoke test, select longest eligible examples")
    p.add_argument("--max-seq-tokens", type=int, default=3072)
    p.add_argument("--min-kept-fraction", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--logging-steps", type=int, default=1)
    p.add_argument("--no-strict-extra", action="store_true", help="Only if A/B sampling omitted STRICT_EXTRA")
    p.add_argument("--allow-online", action="store_true", help="Allow Hugging Face download if weights not already cached")
    return p.parse_args()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_pairs(paths):
    seen, accepted, errors = {}, [], []
    stats = collections.Counter()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing preference file: {path}")
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                stats["rows_read"] += 1
                try:
                    row = json.loads(line)
                except Exception as e:
                    errors.append({"file": str(path), "line": line_no, "error": f"JSON: {e}"})
                    continue
                if not isinstance(row, dict) or row.get("split") != "train":
                    errors.append({"file": str(path), "line": line_no, "error": "Not a train object"})
                    continue
                if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "chosen", "rejected")):
                    errors.append({"file": str(path), "line": line_no, "error": "Missing prompt/chosen/rejected"})
                    continue
                if row["chosen"].strip() == row["rejected"].strip():
                    errors.append({"file": str(path), "line": line_no, "error": "Identical chosen and rejected"})
                    continue
                try:
                    chosen = json.loads(row["chosen"])
                    if not isinstance(chosen, dict) or not isinstance(chosen.get("recommendations"), list):
                        raise ValueError("Chosen JSON lacks recommendations list")
                except Exception as e:
                    errors.append({"file": str(path), "line": line_no, "error": f"Invalid chosen: {e}"})
                    continue
                qid = row.get("query_id")
                if qid is None:
                    errors.append({"file": str(path), "line": line_no, "error": "Missing query_id"})
                    continue
                rec = {k: row[k] for k in ("prompt", "chosen", "rejected")}
                rec["query_id"] = qid
                if qid in seen:
                    prior = seen[qid]
                    if any(prior[k] != rec[k] for k in ("prompt", "chosen", "rejected")):
                        raise ValueError(f"Conflicting duplicate query_id={qid}; resolve input files.")
                    stats["duplicate_exact_skipped"] += 1
                    continue
                seen[qid] = rec
                accepted.append(rec)
                stats["accepted_unique"] += 1
    return accepted, errors, dict(stats)


def load_software():
    try:
        import torch
        import transformers
        import trl
        import peft
        import bitsandbytes
        from packaging.version import Version
        from datasets import Dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
        from peft import PeftModel, prepare_model_for_kbit_training
        from trl import DPOConfig, DPOTrainer
    except Exception as e:
        raise RuntimeError("Could not import DPO requirements in pi7. See underlying traceback.") from e
    # The user has actually demonstrated NF4 forward/backward on this GPU.
    if Version(torch.__version__.split("+")[0]) < Version("2.2"):
        raise RuntimeError(f"torch {torch.__version__} is older than the validated pi7 stack")
    if Version(trl.__version__) != Version("0.11.1"):
        raise RuntimeError(f"Expected TRL 0.11.1; got {trl.__version__}. Check the DPO API.")
    print(f"Libraries: torch={torch.__version__}, trl={trl.__version__}, "
          f"transformers={transformers.__version__}, peft={peft.__version__}, "
          f"bitsandbytes={bitsandbytes.__version__}", flush=True)
    return (torch, Dataset, AutoTokenizer, AutoModelForCausalLM,
            BitsAndBytesConfig, set_seed, PeftModel,
            prepare_model_for_kbit_training, DPOConfig, DPOTrainer)


def render_prompt(tokenizer, user_prompt):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # TRL 0.11.x's tokenize_row prepends BOS itself. Mistral's template also
    # starts with <s>, so remove the first BOS from the STRING to avoid two.
    # Post-tokenization assertions below check that exactly one BOS is used.
    bos = tokenizer.bos_token
    if not bos or not rendered.startswith(bos):
        raise RuntimeError("Unexpected Mistral chat template (missing initial BOS). Check tokenizer/model.")
    return rendered[len(bos):]


def audited_lengths(tokenizer, prompt_without_bos, chosen, rejected):
    """Conservatively budget TRL-added BOS and EOS, without truncating text."""
    counts = []
    prompt_ids = tokenizer(prompt_without_bos, add_special_tokens=False)["input_ids"]
    for answer in (chosen, rejected):
        # Full joint encoding reflects boundary merges as well as possible.
        joined = tokenizer(prompt_without_bos + answer, add_special_tokens=False)["input_ids"]
        separate = tokenizer(answer, add_special_tokens=False)["input_ids"]
        # + BOS and EOS. +8 is guard space for boundary shifts in TRL tokenization.
        counts.append(max(len(joined), len(prompt_ids) + len(separate)) + 2 + 8)
    return counts, len(prompt_ids) + 1


def verify_trl_tokenization(tokenizer, trainer_dataset, examples, seq_limit):
    """Fail before training if TRL has truncated prompts or completion tails."""
    if len(trainer_dataset) != len(examples):
        raise RuntimeError("DPOTrainer changed training dataset size unexpectedly")
    checked = 0
    for i, original in enumerate(examples):
        example = trainer_dataset[i]
        if not all(k in example for k in ("chosen_input_ids", "rejected_input_ids", "chosen_labels", "rejected_labels")):
            raise RuntimeError(f"TRL tokenized row {i} is missing expected token fields")
        for side in ("chosen", "rejected"):
            ids = example[f"{side}_input_ids"]
            labels = example[f"{side}_labels"]
            if not isinstance(ids, list):
                ids = list(ids)
            if not isinstance(labels, list):
                labels = list(labels)
            if len(ids) > seq_limit:
                raise RuntimeError(f"Query {original['query_id']} exceeds token budget AFTER TRL tokenization")
            if tokenizer.bos_token_id is not None:
                if ids[0] != tokenizer.bos_token_id or (len(ids) > 1 and ids[1] == tokenizer.bos_token_id):
                    raise RuntimeError(f"Query {original['query_id']}: missing or repeated BOS token; fix prompt formatting")
            completion = [token_id for token_id, label in zip(ids, labels) if label != -100]
            if len(completion) < 4:
                raise RuntimeError(f"Query {original['query_id']} has empty/nearly empty {side} completion")
            if tokenizer.eos_token_id is not None and completion[-1] != tokenizer.eos_token_id:
                raise RuntimeError(f"Query {original['query_id']} {side} completion missing EOS; possible truncation")
            # Check the END of the chosen/rejected response (where end-truncation manifests).
            original_tail = tokenizer(original[side], add_special_tokens=False)["input_ids"]
            tail_n = min(10, len(original_tail), len(completion) - 1)
            if tail_n and completion[-1-tail_n:-1] != original_tail[-tail_n:]:
                raise RuntimeError(
                    f"Query {original['query_id']} {side} completion tail differs after TRL tokenization. "
                    "Possible truncation/boundary problem. Do not train until investigated."
                )
            checked += 1
    print(f"TRL tokenization verified for {checked} completions: no double BOS, empty tails, or cut EOS.", flush=True)


def main():
    args = parse_args()
    if args.max_examples < 0 or args.batch_size < 1 or args.grad_accum < 1 or args.max_seq_tokens < 256:
        raise ValueError("Invalid --max-examples, --batch-size, --grad-accum, or --max-seq-tokens")
    if not (0 <= args.min_kept_fraction <= 1):
        raise ValueError("--min-kept-fraction must be between 0 and 1")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Reading preference data ...", flush=True)
    rows, invalid, stats = load_pairs(args.pairs)
    write_json(out_dir / "input_audit.json", {
        "sources": [str(p) for p in args.pairs], **stats, "invalid_rows": len(invalid)
    })
    write_json(out_dir / "invalid_input_rows.json", invalid)
    print(f"Input: {len(rows)} unique pairs; invalid rows: {len(invalid)}; "
          f"duplicate exact: {stats.get('duplicate_exact_skipped', 0)}", flush=True)
    if not rows:
        raise RuntimeError("No valid DPO pairs")
    if args.audit_only:
        print("Audit complete; no ML libraries loaded.")
        return

    if not args.allow_online:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    (torch, Dataset, AutoTokenizer, AutoModelForCausalLM,
     BitsAndBytesConfig, set_seed, PeftModel, prepare_model_for_kbit_training,
     DPOConfig, DPOTrainer) = load_software()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=False, local_files_only=not args.allow_online
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    random.Random(args.seed).shuffle(rows)
    prepared = []
    too_long = []
    lengths = []
    extra = "" if args.no_strict_extra else STRICT_EXTRA
    for row in rows:
        prompt_without_bos = render_prompt(tokenizer, row["prompt"] + extra)
        sizes, prompt_len = audited_lengths(tokenizer, prompt_without_bos, row["chosen"], row["rejected"])
        largest = max(sizes)
        lengths.append(largest)
        if largest > args.max_seq_tokens:
            too_long.append({"query_id": row["query_id"], "chosen_budget_tokens": sizes[0],
                             "rejected_budget_tokens": sizes[1]})
            continue
        prepared.append({"query_id": row["query_id"], "prompt": prompt_without_bos,
                         "chosen": row["chosen"], "rejected": row["rejected"],
                         "_length": largest, "_prompt_length": prompt_len})
    write_jsonl(out_dir / "too_long_skipped.jsonl", too_long)
    lengths.sort()
    def quantile(q):
        return lengths[min(len(lengths)-1, round(q*(len(lengths)-1)))]
    report = {
        "unique_pairs": len(rows),
        "max_seq_tokens": args.max_seq_tokens,
        "kept_under_budget": len(prepared),
        "skipped_too_long": len(too_long),
        "kept_fraction": round(len(prepared) / len(rows), 4),
        "length_distribution_with_guard": {"min": lengths[0], "p50": quantile(.5),
                                           "p90": quantile(.9), "max": lengths[-1]},
        "includes_generation_extra_instruction": bool(extra),
        "note": "Conservative token estimate includes 10-token BOS/EOS/boundary budget; TRL tokenization separately verified."
    }
    write_json(out_dir / "token_length_audit.json", report)
    print("Token length audit:", json.dumps(report, indent=2), flush=True)

    # Unlike training, preflight is an audit; it should not fail at the retention threshold.
    if args.preflight_only:
        print(f"Eligible rows: {len(prepared)}. Preflight complete: no base model loaded.")
        return
    if len(prepared) / len(rows) < args.min_kept_fraction:
        raise RuntimeError("Too many pairs exceed token budget; try a larger limit or explicitly use --min-kept-fraction 0 for a smoke test.")
    if not prepared:
        raise RuntimeError("No eligible training pairs")

    if args.pick_longest:
        prepared.sort(key=lambda x: x["_length"], reverse=True)
    if args.max_examples:
        prepared = prepared[:args.max_examples]
    ds_rows = [{k: row[k] for k in ("prompt", "chosen", "rejected")} for row in prepared]
    write_jsonl(out_dir / "actual_training_pairs.jsonl", [
        {"query_id": r["query_id"], **{k: r[k] for k in ("prompt", "chosen", "rejected")}}
        for r in prepared
    ])
    print(f"Training rows selected: {len(prepared)}; "
          f"largest estimated tokens: {max(r['_length'] for r in prepared)}", flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found")
    print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:",
          round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), flush=True)
    if not (args.sft_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing SFT adapter: {args.sft_adapter}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16
    )
    print("Loading 4-bit Mistral on GPU ...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, torch_dtype=torch.float16,
        device_map={"": 0}, low_cpu_mem_usage=True, local_files_only=not args.allow_online
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    print("Loading trainable SFT policy adapter ...", flush=True)
    model = PeftModel.from_pretrained(
        base, str(args.sft_adapter), is_trainable=True, adapter_name=POLICY_ADAPTER
    )
    print("Loading frozen SFT reference adapter ...", flush=True)
    model.load_adapter(str(args.sft_adapter), adapter_name=REF_ADAPTER, is_trainable=False)
    model.set_adapter(POLICY_ADAPTER)
    for name, param in model.named_parameters():
        if f".{REF_ADAPTER}." in name:
            param.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0:
        raise RuntimeError("Policy adapter has no trainable parameters")
    if any(p.requires_grad for n, p in model.named_parameters() if f".{REF_ADAPTER}." in n):
        raise RuntimeError("Frozen reference accidentally trainable")
    print(f"Trainable policy parameters: {trainable:,}", flush=True)

    data = Dataset.from_list(ds_rows)
    config = DPOConfig(
        output_dir=str(out_dir / "trainer_state"),
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, beta=args.beta,
        max_length=args.max_seq_tokens,
        max_prompt_length=args.max_seq_tokens,
        truncation_mode="keep_start",
        model_adapter_name=POLICY_ADAPTER,
        ref_adapter_name=REF_ADAPTER,
        gradient_checkpointing=False,  # Enabled already by prepare_model_for_kbit_training
        fp16=False, bf16=False,
        optim="adamw_torch", lr_scheduler_type="constant", warmup_ratio=0.0,
        logging_strategy="steps", logging_steps=args.logging_steps, logging_first_step=True,
        save_strategy="no", report_to="none", dataloader_num_workers=0,
        remove_unused_columns=False, seed=args.seed
    )
    print("Initializing TRL 0.11.1 DPOTrainer ...", flush=True)
    trainer = DPOTrainer(model=model, ref_model=None, args=config, train_dataset=data, tokenizer=tokenizer)
    print("Checking post-TRL tokenization before first optimizer step ...", flush=True)
    verify_trl_tokenization(tokenizer, trainer.train_dataset, prepared, args.max_seq_tokens)

    adapter_out = out_dir / "final_train_adapter"
    if adapter_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing adapter: {adapter_out}. Choose a new --out-dir")
    print("Starting DPO training ...", flush=True)
    result = trainer.train()
    print("Training finished:", result, flush=True)
    write_json(out_dir / "train_log_history.json", trainer.state.log_history)
    write_json(out_dir / "train_metrics.json", result.metrics)

    # Save only the updated policy adapter; keep reference and original SFT untouched.
    model.set_adapter(POLICY_ADAPTER)
    model.save_pretrained(str(adapter_out), selected_adapters=[POLICY_ADAPTER], safe_serialization=True)
    child = adapter_out / POLICY_ADAPTER  # PEFT saves named adapter inside subfolder
    if child.is_dir() and (child / "adapter_config.json").is_file():
        for source in child.iterdir():
            target = adapter_out / source.name
            if target.exists():
                raise FileExistsError(f"Adapter export conflict: {target}")
            shutil.move(str(source), str(target))
        child.rmdir()
    if not (adapter_out / "adapter_config.json").is_file():
        raise RuntimeError(f"Adapter not found at {adapter_out}. Inspect PEFT output")
    tokenizer.save_pretrained(str(adapter_out))
    print(f"Saved updated DPO policy adapter: {adapter_out}", flush=True)
    print("Original SFT adapter remains unchanged; evaluate on validation before another iteration.", flush=True)


if __name__ == "__main__":
    main()
