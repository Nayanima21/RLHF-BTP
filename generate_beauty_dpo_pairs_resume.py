##example usage
## python generate_beauty_dpo_pairs_resume.py --start-row 665 --max-examples 0 --out-dir "git_folder\RLHF-BTP\beauty_dpo_pairs_part2"

from __future__ import annotations

import argparse
import gc
import importlib.machinery
import json
import math
import os
import random
import re
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

# Keep everything offline/local.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
ACTUAL_CODE_DIR = ROOT / "git_folder" / "RLHF-BTP"

DEFAULT_BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_ADAPTER = ROOT / "mistral_beauty_sft_out4" / "checkpoint-50"
DEFAULT_PROMPTS = ACTUAL_CODE_DIR / "beauty_prompt_examples2.jsonl"
DEFAULT_OUTPUT = ACTUAL_CODE_DIR / "beauty_dpo_pairs3"

ASIN_RE = re.compile(r"\bB[0-9A-Z]{9}\b")


def install_fake_bitsandbytes() -> None:
    """Allow PEFT import in environments where bitsandbytes is broken/unusable."""
    try:
        import bitsandbytes  # noqa: F401
        return
    except Exception:
        pass

    for key in list(sys.modules):
        if key == "bitsandbytes" or key.startswith("bitsandbytes."):
            del sys.modules[key]

    def make_module(name: str, is_pkg: bool = False) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__file__ = f"<fake {name}>"
        module.__spec__ = importlib.machinery.ModuleSpec(
            name,
            loader=None,
            is_package=is_pkg,
        )
        if is_pkg:
            module.__path__ = []
        return module

    bnb = make_module("bitsandbytes", is_pkg=True)
    bnb.__version__ = "0.0.0"

    for child in (
        "nn",
        "optim",
        "functional",
        "autograd",
        "cuda_setup",
        "research",
        "utils",
        "triton",
        "cextension",
    ):
        module = make_module(f"bitsandbytes.{child}", child in {"research", "triton"})
        setattr(bnb, child, module)
        sys.modules[f"bitsandbytes.{child}"] = module

    sys.modules["bitsandbytes"] = bnb


install_fake_bitsandbytes()

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate DPO chosen/rejected pairs for the Beauty RecLAIF reproduction."
    )

    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)

    parser.add_argument("--split", default="train", choices=["train"])
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument(
        "--start-row",
        type=int,
        default=0,
        help="Start processing from this zero-based index in the filtered train split.",
    ) #
    parser.add_argument("--seed", type=int, default=42)

    # Generation. Defaults deliberately separated to reduce A/B ties.
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-input-check", type=int, default=8192)
    parser.add_argument("--temperature-a", type=float, default=0.4)
    parser.add_argument("--temperature-b", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-resample-attempts", type=int, default=2)

    # Judge.
    parser.add_argument("--judge-model", default="gemma4:31b")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--judge-timeout", type=int, default=600)

    # Filtering.
    parser.add_argument(
        "--require-both-valid",
        action="store_true",
        help="Skip a pair unless both sampled responses are strict-valid.",
    )
    parser.add_argument(
        "--keep-invalid-pairs",
        action="store_true",
        help="Allow judge comparison even if both responses are invalid. Not recommended.",
    )
    parser.add_argument(
        "--skip-no-history",
        action="store_true",
        default=True,
        help="Skip prompts with no [History Item 1]. Default: enabled.",
    )
    parser.add_argument(
        "--no-skip-no-history",
        dest="skip_no_history",
        action="store_false",
        help="Do not skip cold-start/no-history prompts.",
    )
    parser.add_argument(
        "--no-strict-extra-instruction",
        action="store_true",
        help="Do not append the extra strict JSON/product_id instruction to the SFT generator prompt.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite previous output files. Default: enabled.",
    )
    parser.add_argument(
        "--append",
        dest="overwrite",
        action="store_false",
        help="Append to existing output files instead of overwriting.",
    )

    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[WARN] bad JSONL line {line_no}: {exc}")
    return rows


def write_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_prompt(row: dict[str, Any]) -> str:
    for key in ("cleaned_prompt", "original_prompt", "prompt", "input"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("No usable prompt field found")


def get_candidates(row: dict[str, Any]) -> list[str]:
    for key in ("candidate_product_ids", "candidate_ids", "candidates", "candidate_asins"):
        value = row.get(key)
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
    return []


def get_gold(row: dict[str, Any]) -> Optional[str]:
    value = row.get("target_product_id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

    return None


def parse_prediction(text: str, candidates: list[str]) -> dict[str, Any]:
    candidate_set = set(candidates)
    obj = extract_json_object(text)

    ranked_ids: list[str] = []
    raw_ids: list[str] = []
    ranks: list[int] = []
    reasons: list[str] = []
    query_intent: list[str] = []

    if obj is not None:
        intents = obj.get("query_intent")
        if isinstance(intents, list):
            query_intent = [str(item).strip() for item in intents if str(item).strip()]

        recs = obj.get("recommendations")
        if isinstance(recs, list):
            for rec in recs:
                if not isinstance(rec, dict):
                    continue

                product_id = None
                for key in ("product_id", "item_id", "asin", "id"):
                    value = rec.get(key)
                    if isinstance(value, str) and value.strip():
                        product_id = value.strip()
                        break

                if product_id:
                    raw_ids.append(product_id)
                    if product_id in candidate_set and product_id not in ranked_ids:
                        ranked_ids.append(product_id)

                if isinstance(rec.get("rank"), int):
                    ranks.append(rec["rank"])

                if isinstance(rec.get("reason"), str):
                    reasons.append(rec["reason"].strip())

    parsed_from = "json"
    if obj is None or not raw_ids:
        parsed_from = "fallback"
        raw_ids = ASIN_RE.findall(text)
        ranked_ids = []
        for product_id in raw_ids:
            if product_id in candidate_set and product_id not in ranked_ids:
                ranked_ids.append(product_id)

    exact_count = len(candidates)
    json_schema_valid = obj is not None and isinstance(obj.get("recommendations"), list)
    ids_valid = (
        len(raw_ids) == exact_count
        and len(set(raw_ids)) == exact_count
        and set(raw_ids) == candidate_set
    )
    ranks_valid = ranks == list(range(1, exact_count + 1))
    reasons_valid = len(reasons) == exact_count and all(reasons)
    intent_valid = 1 <= len(query_intent) <= 3

    strict_valid = (
        json_schema_valid
        and ids_valid
        and ranks_valid
        and reasons_valid
        and intent_valid
    )

    return {
        "parsed_from": parsed_from,
        "ranked_ids": ranked_ids,
        "raw_product_ids": raw_ids,
        "query_intent": query_intent,
        "strict_valid": strict_valid,
        "validation": {
            "json_schema_valid": json_schema_valid,
            "ids_valid": ids_valid,
            "ranks_valid": ranks_valid,
            "reasons_valid": reasons_valid,
            "intent_valid": intent_valid,
        },
    }


def hit_at_k(ranked: list[str], gold: Optional[str], k: int) -> float:
    if not gold:
        return float("nan")
    return float(gold in ranked[:k])


def ndcg_at_k(ranked: list[str], gold: Optional[str], k: int) -> float:
    if not gold:
        return float("nan")
    top_k = ranked[:k]
    if gold not in top_k:
        return 0.0
    rank = top_k.index(gold) + 1
    return 1.0 / math.log2(rank + 1)

def format_metric(value: float) -> str:
    """
    Format metric values for readable debug messages.
    Handles nan safely.
    """
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.4f}"

def metric_is_better(a_value: float, b_value: float, eps: float = 1e-12) -> int:
    """
    Return:
      1  if A is better
     -1  if B is better
      0  if tied or not comparable
    """
    a_nan = isinstance(a_value, float) and math.isnan(a_value)
    b_nan = isinstance(b_value, float) and math.isnan(b_value)

    if a_nan and b_nan:
        return 0
    if a_nan and not b_nan:
        return -1
    if b_nan and not a_nan:
        return 1

    if a_value > b_value + eps:
        return 1
    if b_value > a_value + eps:
        return -1
    return 0


def compare_valid_responses_by_ground_truth(
    parsed_a: dict[str, Any],
    parsed_b: dict[str, Any],
    gold: Optional[str],
) -> dict[str, Any]:
    """
    Compare two strict-valid responses using the dataset ground-truth item.

    Priority:
      1. Higher NDCG@3
      2. Higher Hit@3
      3. Higher Hit@1
      4. Tie -> judge needed
    """
    a_ranked = parsed_a["ranked_ids"]
    b_ranked = parsed_b["ranked_ids"]

    a_ndcg3 = ndcg_at_k(a_ranked, gold, 3)
    b_ndcg3 = ndcg_at_k(b_ranked, gold, 3)

    cmp_ndcg3 = metric_is_better(a_ndcg3, b_ndcg3)
    if cmp_ndcg3 == 1:
        return {
            "winner": "A",
            "source": "auto_metric_ndcg@3",
            "reason": f"A has higher NDCG@3: {format_metric(a_ndcg3)} > {format_metric(b_ndcg3)}",
        }
    if cmp_ndcg3 == -1:
        return {
            "winner": "B",
            "source": "auto_metric_ndcg@3",
            "reason": f"B has higher NDCG@3: {format_metric(b_ndcg3)} > {format_metric(a_ndcg3)}",
        }

    a_hit3 = hit_at_k(a_ranked, gold, 3)
    b_hit3 = hit_at_k(b_ranked, gold, 3)

    cmp_hit3 = metric_is_better(a_hit3, b_hit3)
    if cmp_hit3 == 1:
        return {
            "winner": "A",
            "source": "auto_metric_hit@3",
            "reason": f"A has higher Hit@3: {format_metric(a_hit3)} > {format_metric(b_hit3)}",
        }
    if cmp_hit3 == -1:
        return {
            "winner": "B",
            "source": "auto_metric_hit@3",
            "reason": f"B has higher Hit@3: {format_metric(b_hit3)} > {format_metric(a_hit3)}",
        }

    a_hit1 = hit_at_k(a_ranked, gold, 1)
    b_hit1 = hit_at_k(b_ranked, gold, 1)

    cmp_hit1 = metric_is_better(a_hit1, b_hit1)
    if cmp_hit1 == 1:
        return {
            "winner": "A",
            "source": "auto_metric_hit@1",
            "reason": f"A has higher Hit@1: {format_metric(a_hit1)} > {format_metric(b_hit1)}",
        }
    if cmp_hit1 == -1:
        return {
            "winner": "B",
            "source": "auto_metric_hit@1",
            "reason": f"B has higher Hit@1: {format_metric(b_hit1)} > {format_metric(a_hit1)}",
        }

    return {
        "winner": None,
        "source": "needs_judge",
        "reason": "A and B are tied on NDCG@3, Hit@3, and Hit@1.",
    }


def choose_pair_before_judge(
    parsed_a: dict[str, Any],
    parsed_b: dict[str, Any],
    gold: Optional[str],
) -> dict[str, Any]:
    """
    Decide whether we can choose A/B without calling Gemma.

    Return:
      winner = "A" or "B" -> automatic decision
      winner = None and source = "skip_both_invalid" -> skip
      winner = None and source = "needs_judge" -> call Gemma
    """
    a_valid = parsed_a["strict_valid"]
    b_valid = parsed_b["strict_valid"]

    if a_valid and not b_valid:
        return {
            "winner": "A",
            "source": "auto_validity",
            "reason": "A is strict-valid and B is invalid.",
        }

    if b_valid and not a_valid:
        return {
            "winner": "B",
            "source": "auto_validity",
            "reason": "B is strict-valid and A is invalid.",
        }

    if not a_valid and not b_valid:
        return {
            "winner": None,
            "source": "skip_both_invalid",
            "reason": "Both responses are invalid.",
        }

    return compare_valid_responses_by_ground_truth(
        parsed_a=parsed_a,
        parsed_b=parsed_b,
        gold=gold,
    )

def normalize_for_similarity(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


class SFTGenerator:
    def __init__(self, args: argparse.Namespace) -> None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.base_model,
            use_fast=False,
            local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Loading base model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )

        print("Loading SFT adapter...")
        self.model = PeftModel.from_pretrained(
            self.model,
            str(args.adapter),
            is_trainable=False,
        )

        self.model.eval()
        self.max_new_tokens = args.max_new_tokens
        self.max_input_check = args.max_input_check
        self.top_p = args.top_p
        self.append_strict_instruction = not args.no_strict_extra_instruction

    @torch.inference_mode()
    def generate(self, prompt: str, temperature: float, seed: int) -> str:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        strict_extra_instruction = """

Important:
- Return compact JSON only.
- Copy product_id values exactly from the candidate list.
- Do not shorten, modify, invent, or complete product_id values.
- Every candidate product_id must appear exactly once.
- The output is invalid if even one product_id character is wrong.
"""
        full_prompt = prompt + (strict_extra_instruction if self.append_strict_instruction else "")

        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": full_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            rendered,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=False,
        )

        input_len = inputs["input_ids"].shape[1]
        if input_len + self.max_new_tokens > self.max_input_check:
            print(
                f"[WARN] long example: input={input_len}, "
                f"new={self.max_new_tokens}, total={input_len + self.max_new_tokens}"
            )

        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}

        output = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        generated = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

def compact_response_for_judge(response_text: str, parsed: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
    """
    Create a short representation of a recommendation response for Gemma judge.

    We avoid sending the full response text to Gemma.
    Instead, we send:
      - strict validity
      - validation flags
      - query_intent
      - top-k recommendations with product_id, rank, reason if available
    """
    obj = extract_json_object(response_text)

    compact_recs = []

    if isinstance(obj, dict):
        recs = obj.get("recommendations")

        if isinstance(recs, list):
            for rec in recs[:top_k]:
                if not isinstance(rec, dict):
                    continue

                product_id = None
                for key in ("product_id", "item_id", "asin", "id"):
                    value = rec.get(key)
                    if isinstance(value, str) and value.strip():
                        product_id = value.strip()
                        break

                compact_recs.append(
                    {
                        "rank": rec.get("rank"),
                        "product_id": product_id,
                        "reason": rec.get("reason", ""),
                    }
                )

    return {
        "strict_valid": parsed["strict_valid"],
        "validation": parsed.get("validation", {}),
        "query_intent": parsed.get("query_intent", []),
        "ranked_product_ids_top_k": parsed.get("ranked_ids", [])[:top_k],
        "top_recommendations": compact_recs,
    }

def build_judge_prompt(
    prompt: str,
    response_a: str,
    response_b: str,
    parsed_a: dict[str, Any],
    parsed_b: dict[str, Any],
) -> str:
    """
    Very compact judge prompt for tied valid-vs-valid cases.

    Important:
    - We do NOT include the full original Beauty prompt.
    - We do NOT include the full model responses.
    - Gemma is only used after automatic validity and ranking-metric checks are tied.
    - Therefore Gemma only acts as a soft tie-breaker.
    """
    del prompt  # keep function signature unchanged, but do not pass full prompt to Gemma

    compact_a = compact_response_for_judge(response_a, parsed_a, top_k=3)
    compact_b = compact_response_for_judge(response_b, parsed_b, top_k=3)

    return f"""You are a strict tie-breaker judge for a Beauty product recommendation task.

Automatic checks have already been done:
- validity was checked
- candidate product_id correctness was checked
- ranking metrics were checked
- automatic rules could not decide a winner

Your job:
Choose which response is better as a soft-quality tie-breaker.

Use these criteria:
1. More specific and useful reasons.
2. Better consistency between query_intent and top recommendations.
3. Better internal consistency between ranking and reasons.
4. Less redundancy among top recommendations.
5. Clearer explanation style.

Do not generate a new recommendation.
Do not output query_intent.
Do not output recommendations.
Do not return tie.
Do not use external product knowledge.

Response A compact representation:
{json.dumps(compact_a, ensure_ascii=False)}

Response B compact representation:
{json.dumps(compact_b, ensure_ascii=False)}

Return compact JSON only.
Use exactly one of these schemas:
{{"winner":"A","reason":"short reason"}}
{{"winner":"B","reason":"short reason"}}
"""

def judge_pair(
    prompt: str,
    response_a: str,
    response_b: str,
    parsed_a: dict[str, Any],
    parsed_b: dict[str, Any],
    model: str,
    url: str,
    timeout: int,
) -> dict[str, Any]:
    judge_prompt = build_judge_prompt(prompt, response_a, response_b, parsed_a, parsed_b)

    payload = json.dumps(
        {
            "model": model,
            "prompt": judge_prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "keep_alive": "30m",
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response_handle:
            outer = json.loads(response_handle.read().decode("utf-8"))

        raw = str(outer.get("response", "")).strip()
        parsed = extract_json_object(raw) or {}
        winner = str(parsed.get("winner", "")).strip().upper()
        reason = str(parsed.get("reason", "")).strip()

        if winner not in {"A", "B"}:
            return {
                "winner": None,
                "reason": reason,
                "raw": raw,
                "error": f"bad winner: {winner!r}",
            }

        return {"winner": winner, "reason": reason, "raw": raw, "error": None}

    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        return {"winner": None, "reason": "", "raw": "", "error": str(exc)}


def main() -> None:
    args = parse_args()

    args.adapter = args.adapter.resolve()
    args.prompt_file = args.prompt_file.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dpo_path = args.out_dir / "beauty_dpo_pairs_train.jsonl"
    debug_path = args.out_dir / "beauty_dpo_generation_debug.jsonl"
    skipped_path = args.out_dir / "beauty_dpo_skipped.jsonl"

    if args.overwrite:
        for path in (dpo_path, debug_path, skipped_path):
            if path.exists():
                path.unlink()

    if not (args.adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"SFT adapter not found: {args.adapter}")
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")

    random.seed(args.seed)
    set_seed(args.seed)

    rows = read_jsonl(args.prompt_file)
    rows = [
        row for row in rows
        if str(row.get("split", "")).lower() == args.split
    ]

    total_train_rows = len(rows)

    if not 0 <= args.start_row < total_train_rows:
        raise ValueError(
            f"Invalid --start-row {args.start_row}. "
            f"Train split contains {total_train_rows} rows."
        )

    # Skip all rows already processed.
    rows = rows[args.start_row:]

    # 0 means process every remaining row.
    if args.max_examples > 0:
        rows = rows[:args.max_examples]

    print(f"Total training examples: {total_train_rows}")
    print(f"Starting from train row index: {args.start_row}")
    print(f"Remaining examples selected: {len(rows)}")
    if not rows:
        raise RuntimeError("No train rows found.")

    print(f"Loaded {len(rows)} train examples for DPO pair generation")
    print(
        "Generation settings: "
        f"temperature_a={args.temperature_a}, temperature_b={args.temperature_b}, top_p={args.top_p}"
    )

    generator = SFTGenerator(args)

    stats = {
        "total_rows_seen": 0,
        "total_pairs_attempted": 0,
        "written": 0,
        # How chosen/rejected pairs were selected.
        "auto_validity_chosen": 0,
        "auto_metric_chosen": 0,
        "judge_chosen": 0,
        "judge_calls": 0,

        # Failure / skip reasons.
        "judge_errors": 0,
        "skipped_invalid": 0,
        "skipped_both_invalid": 0,
        "skipped_require_both_valid": 0,
        "skipped_no_history": 0,
        "skipped_no_candidates": 0,

        # Sampling diagnostics.
        "resampled_b": 0,
    }
    for idx, row in enumerate(rows, 1):
        stats["total_rows_seen"] += 1

        prompt = get_prompt(row)
        candidates = get_candidates(row)
        gold = get_gold(row)

        if args.skip_no_history and "[History Item 1]" not in prompt:
            stats["skipped_no_history"] += 1
            write_jsonl_record(
                skipped_path,
                {"query_id": row.get("query_id"), "reason": "no_history_for_dpo"},
            )
            continue

        if not candidates:
            stats["skipped_no_candidates"] += 1
            write_jsonl_record(
                skipped_path,
                {"query_id": row.get("query_id"), "reason": "no_candidates"},
            )
            continue

        response_a = generator.generate(
            prompt,
            temperature=args.temperature_a,
            seed=args.seed + idx * 2,
        )

        response_b = generator.generate(
            prompt,
            temperature=args.temperature_b,
            seed=args.seed + idx * 2 + 1,
        )

        # If A and B are identical, try to resample B a few times.
        for attempt in range(args.max_resample_attempts):
            if normalize_for_similarity(response_a) != normalize_for_similarity(response_b):
                break
            stats["resampled_b"] += 1
            response_b = generator.generate(
                prompt,
                temperature=max(args.temperature_b, 0.9),
                seed=args.seed + idx * 100 + attempt + 7,
            )

        parsed_a = parse_prediction(response_a, candidates)
        parsed_b = parse_prediction(response_b, candidates)

        stats["total_pairs_attempted"] += 1

        # ------------------------------------------------------------
        # Automatic selection before calling Gemma
        # ------------------------------------------------------------
        # Priority:
        #   1. If --require-both-valid is active and one response is invalid -> skip.
        #   2. If exactly one response is valid -> choose the valid one automatically.
        #   3. If both responses are invalid -> skip.
        #   4. If both are valid -> choose by NDCG@3 / Hit@3 / Hit@1.
        #   5. Only if metrics are tied -> call Gemma judge.
        # ------------------------------------------------------------

        if args.require_both_valid and not (parsed_a["strict_valid"] and parsed_b["strict_valid"]):
            stats["skipped_require_both_valid"] += 1
            stats["skipped_invalid"] += 1

            write_jsonl_record(
                skipped_path,
                {
                    "query_id": row.get("query_id"),
                    "reason": "one_or_both_responses_invalid_require_both_valid",
                    "a_strict_valid": parsed_a["strict_valid"],
                    "b_strict_valid": parsed_b["strict_valid"],
                    "a_validation": parsed_a["validation"],
                    "b_validation": parsed_b["validation"],
                    "response_a": response_a,
                    "response_b": response_b,
                },
            )
            continue

        decision = choose_pair_before_judge(
            parsed_a=parsed_a,
            parsed_b=parsed_b,
            gold=gold,
        )

        winner = decision["winner"]
        selection_source = decision["source"]
        selection_reason = decision["reason"]

        judge = {
            "winner": winner,
            "reason": selection_reason,
            "raw": "",
            "error": None,
        }

        if selection_source == "skip_both_invalid":
            stats["skipped_both_invalid"] += 1
            stats["skipped_invalid"] += 1

            write_jsonl_record(
                skipped_path,
                {
                    "query_id": row.get("query_id"),
                    "reason": "both_responses_invalid",
                    "selection_source": selection_source,
                    "selection_reason": selection_reason,
                    "a_validation": parsed_a["validation"],
                    "b_validation": parsed_b["validation"],
                    "response_a": response_a,
                    "response_b": response_b,
                },
            )
            continue

        if selection_source == "auto_validity":
            stats["auto_validity_chosen"] += 1

        elif selection_source.startswith("auto_metric"):
            stats["auto_metric_chosen"] += 1

        elif selection_source == "needs_judge":
            stats["judge_calls"] += 1

            judge = judge_pair(
                prompt=prompt,
                response_a=response_a,
                response_b=response_b,
                parsed_a=parsed_a,
                parsed_b=parsed_b,
                model=args.judge_model,
                url=args.ollama_url,
                timeout=args.judge_timeout,
            )

            winner = judge["winner"]
            selection_source = "judge"
            selection_reason = judge["reason"]

            if judge["error"] is not None or winner is None:
                stats["judge_errors"] += 1

                write_jsonl_record(
                    skipped_path,
                    {
                        "query_id": row.get("query_id"),
                        "reason": "judge_error",
                        "selection_source": selection_source,
                        "selection_reason": selection_reason,
                        "judge": judge,
                        "a_strict_valid": parsed_a["strict_valid"],
                        "b_strict_valid": parsed_b["strict_valid"],
                        "a_validation": parsed_a["validation"],
                        "b_validation": parsed_b["validation"],
                        "response_a": response_a,
                        "response_b": response_b,
                    },
                )
                continue

            stats["judge_chosen"] += 1

        else:
            raise RuntimeError(f"Unknown selection source: {selection_source}")

        if winner == "A":
            chosen = response_a
            rejected = response_b
            chosen_parsed = parsed_a
            rejected_parsed = parsed_b
        else:
            chosen = response_b
            rejected = response_a
            chosen_parsed = parsed_b
            rejected_parsed = parsed_a

        dpo_record = {
            "query_id": row.get("query_id"),
            "split": args.split,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
        }

        debug_record = {
            "query_id": row.get("query_id"),
            "split": args.split,
            "gold_product_id": gold,
            "candidate_product_ids": candidates,
            "winner": winner,
            "selection_source": selection_source,
            "selection_reason": selection_reason,
            "judge_reason": judge["reason"],
            "judge_raw": judge["raw"],
            "a_strict_valid": parsed_a["strict_valid"],
            "b_strict_valid": parsed_b["strict_valid"],
            "a_validation": parsed_a["validation"],
            "b_validation": parsed_b["validation"],
            "a_hit@1": hit_at_k(parsed_a["ranked_ids"], gold, 1),
            "b_hit@1": hit_at_k(parsed_b["ranked_ids"], gold, 1),
            "a_hit@3": hit_at_k(parsed_a["ranked_ids"], gold, 3),
            "b_hit@3": hit_at_k(parsed_b["ranked_ids"], gold, 3),
            "a_ndcg@3": ndcg_at_k(parsed_a["ranked_ids"], gold, 3),
            "b_ndcg@3": ndcg_at_k(parsed_b["ranked_ids"], gold, 3),
            "chosen_strict_valid": chosen_parsed["strict_valid"],
            "rejected_strict_valid": rejected_parsed["strict_valid"],
            "response_a": response_a,
            "response_b": response_b,
        }

        write_jsonl_record(dpo_path, dpo_record)
        write_jsonl_record(debug_path, debug_record)
        stats["written"] += 1

        if idx % 10 == 0:
            print(
                f"[DPO-GEN] {idx}/{len(rows)} | "
                f"written={stats['written']} | "
                f"auto_validity={stats['auto_validity_chosen']} | "
                f"auto_metric={stats['auto_metric_chosen']} | "
                f"judge_chosen={stats['judge_chosen']} | "
                f"judge_calls={stats['judge_calls']} | "
                f"judge_errors={stats['judge_errors']} | "
                f"skipped_invalid={stats['skipped_invalid']} | "
                f"skipped_no_history={stats['skipped_no_history']}"
            )

    print("\nDONE")
    print(json.dumps(stats, indent=2))

    print("\nSaved DPO pairs:")
    print(dpo_path)

    print("\nSaved debug file:")
    print(debug_path)

    print("\nSaved skipped file:")
    print(skipped_path)

    del generator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
