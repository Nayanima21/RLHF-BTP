"""Evaluate base and SFT Mistral on the official Beauty valid/test splits.

The script writes one JSONL record per example and a JSON/CSV summary. It
measures strict format validity, Hit@1, Hit@3, NDCG@3, semantic diversity,
and (optionally) Gemma-judged explainability.

Examples:
    python evaluate_sft_vs_nonsft_mistral.py --models sft --splits valid --max-examples 20 --skip-diversity
    python evaluate_sft_vs_nonsft_mistral.py --models base sft --splits valid test
    python evaluate_sft_vs_nonsft_mistral.py --models sft --splits valid --judge-explainability
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import re
import sys
import types
import importlib.machinery
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Optional
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent
ACTUAL_CODE_DIR = ROOT / "git_folder" / "RLHF-BTP"
DEFAULT_BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_ADAPTER = ROOT / "mistral_beauty_sft_out4" / "checkpoint-50"
DEFAULT_PROMPTS = ACTUAL_CODE_DIR / "beauty_prompt_examples2.jsonl"
DEFAULT_OUTPUT = ACTUAL_CODE_DIR / "beauty_eval_results_4" ##


def install_fake_bitsandbytes() -> None:
    """Allow PEFT import in environments with a broken bitsandbytes install."""
    try:
        import bitsandbytes  # noqa: F401
        return
    except Exception:
        pass

    for key in list(sys.modules):
        if key == "bitsandbytes" or key.startswith("bitsandbytes."):
            del sys.modules[key]

    def make_module(name: str, is_pkg: bool = False):
        module = types.ModuleType(name)
        module.__file__ = f"<fake {name}>"
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_pkg)
        if is_pkg:
            module.__path__ = []
        return module

    bnb = make_module("bitsandbytes", is_pkg=True)
    bnb.__version__ = "0.0.0"
    for child in (
        "nn", "optim", "functional", "autograd", "cuda_setup", "research",
        "utils", "triton", "cextension",
    ):
        module = make_module(f"bitsandbytes.{child}", child in {"research", "triton"})
        setattr(bnb, child, module)
        sys.modules[f"bitsandbytes.{child}"] = module
    sys.modules["bitsandbytes"] = bnb


install_fake_bitsandbytes()

try:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
except ImportError as exc:
    raise SystemExit(
        "Missing ML dependencies. Run this script in the environment used for SFT, "
        "with torch, transformers, accelerate, and peft installed."
    ) from exc


ASIN_RE = re.compile(r"\bB[0-9A-Z]{9}\b")
CANDIDATE_BLOCK_RE = re.compile(
    r"\[Candidate Item \d+\]\s*(.*?)(?=\n\[Candidate Item \d+\]|\n\nTask:)",
    re.DOTALL,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", choices=["base", "sft"], default=["base", "sft"])
    parser.add_argument("--splits", nargs="+", choices=["valid", "test"], default=["valid", "test"])
    parser.add_argument("--max-examples", type=int, help="Smoke-test limit per split.")
    parser.add_argument("--max-input-tokens", type=int, default=100000)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-diversity", action="store_true")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence Transformer used for pairwise cosine-distance diversity.",
    )
    parser.add_argument("--judge-explainability", action="store_true")
    parser.add_argument("--judge-model", default="gemma4:31b")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--judge-timeout", type=int, default=600)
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
                print(f"[WARN] skipping JSONL line {line_no}: {exc}")
    return rows


def get_prompt(row: dict[str, Any]) -> str:
    for key in ("cleaned_prompt", "original_prompt", "prompt", "input"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError("No usable prompt field found.")


def get_candidates(row: dict[str, Any]) -> list[str]:
    for key in ("candidate_product_ids", "candidate_ids", "candidates", "candidate_asins"):
        value = row.get(key)
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
    return []


def get_gold(row: dict[str, Any]) -> Optional[str]:
    for key in (
        "target_product_id", "ground_truth_product_id", "gold_product_id",
        "label_product_id", "answer_product_id", "next_item_id",
        "next_product_id", "positive_product_id", "target", "label", "answer", "gold",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for subkey in ("product_id", "item_id", "asin", "target_product_id"):
                nested = value.get(subkey)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(cleaned[start : end + 1])
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            pass
    return None


def parse_prediction(text: str, candidates: list[str]) -> dict[str, Any]:
    """Parse without padding; incomplete output must remain invalid."""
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
        recommendations = obj.get("recommendations")
        if isinstance(recommendations, list):
            for recommendation in recommendations:
                if not isinstance(recommendation, dict):
                    continue
                product_id = next(
                    (
                        recommendation[key].strip()
                        for key in ("product_id", "item_id", "asin", "id")
                        if isinstance(recommendation.get(key), str) and recommendation[key].strip()
                    ),
                    None,
                )
                if product_id:
                    raw_ids.append(product_id)
                    if product_id in candidate_set and product_id not in ranked_ids:
                        ranked_ids.append(product_id)
                if isinstance(recommendation.get("rank"), int):
                    ranks.append(recommendation["rank"])
                if isinstance(recommendation.get("reason"), str):
                    reasons.append(recommendation["reason"].strip())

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
    strict_valid = json_schema_valid and ids_valid and ranks_valid and reasons_valid and intent_valid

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
    return float("nan") if not gold else float(gold in ranked[:k])


def ndcg_at_k(ranked: list[str], gold: Optional[str], k: int) -> float:
    if not gold:
        return float("nan")
    if gold not in ranked[:k]:
        return 0.0
    return 1.0 / math.log2(ranked[:k].index(gold) + 2)


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    usable = [
        float(value) for value in values
        if isinstance(value, (int, float)) and not math.isnan(float(value))
    ]
    return sum(usable) / len(usable) if usable else None


def extract_candidate_texts(prompt: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for block in CANDIDATE_BLOCK_RE.findall(prompt):
        id_match = re.search(r"^item_id:\s*(\S+)", block, re.MULTILINE)
        if not id_match:
            continue
        parts: list[str] = []
        for field in ("title", "store", "brand", "features", "description"):
            match = re.search(rf"^{field}:\s*(.*)$", block, re.MULTILINE)
            if match and match.group(1).strip() not in {"", "[missing]"}:
                parts.append(match.group(1).strip())
        result[id_match.group(1).strip()] = " | ".join(parts) or id_match.group(1).strip()
    return result


class DiversityScorer:
    def __init__(self, model_name: str, local_files_only: bool) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Diversity requires sentence-transformers. Install it with "
                "`pip install sentence-transformers`, or pass --skip-diversity."
            ) from exc
        self.model = SentenceTransformer(model_name, local_files_only=local_files_only)
        self.cache: dict[str, Any] = {}

    def score(self, product_ids: list[str], product_texts: dict[str, str]) -> Optional[float]:
        ids = product_ids[:3]
        if len(ids) < 2 or any(product_id not in product_texts for product_id in ids):
            return None
        missing = [product_id for product_id in ids if product_id not in self.cache]
        if missing:
            embeddings = self.model.encode(
                [product_texts[product_id] for product_id in missing],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            self.cache.update(zip(missing, embeddings))
        distances = [
            1.0 - float(self.cache[ids[left]] @ self.cache[ids[right]])
            for left in range(len(ids))
            for right in range(left + 1, len(ids))
        ]
        return sum(distances) / len(distances)


def judge_explainability(
    prompt: str,
    response: str,
    model: str,
    url: str,
    timeout: int,
) -> dict[str, Any]:
    judge_prompt = f"""You are evaluating the explainability of a recommendation response.
Score it from 1 to 100 using only these criteria:
1. The inferred preferences accurately reflect the user's history.
2. Every recommendation has a clear, specific, grounded reason.
3. Reasons explain the connection between the item and user need.
Do not score recommendation accuracy separately. Return compact JSON only:
{{"score": 1, "reason": "short justification"}}

ORIGINAL TASK:
{prompt}

MODEL RESPONSE:
{response}
"""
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
    request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response_handle:
            outer = json.loads(response_handle.read().decode("utf-8"))
        parsed = extract_json_object(str(outer.get("response", ""))) or {}
        score = parsed.get("score")
        if not isinstance(score, (int, float)) or not 1 <= float(score) <= 100:
            raise ValueError(f"invalid explainability score: {score!r}")
        return {"score": float(score), "reason": str(parsed.get("reason", "")).strip(), "error": None}
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        return {"score": None, "reason": "", "error": str(exc)}


class Generator:
    def __init__(self, args: argparse.Namespace, adapter: Optional[Path]) -> None:
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.base_model,            
            use_fast=False,
            local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        if adapter is not None:
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False)
        self.model.eval()
        self.max_input_tokens = args.max_input_tokens
        self.max_new_tokens = args.max_new_tokens

    @torch.inference_mode()
    def generate(self, prompt: str) -> str:
        prompt = prompt + """

        Important:
        - Return compact JSON only.
        - Copy product_id values exactly from the candidate list.
        - Do not shorten, modify, invent, or complete product_id values.
        - Every candidate product_id must appear exactly once.
        - The output is invalid if even one product_id character is wrong.
        """

        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            rendered,
            return_tensors="pt",
            truncation=False,
            #max_length=self.max_input_tokens,
            add_special_tokens=False,
        )
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        output = self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        generated = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate(
    args: argparse.Namespace,
    model_name: str,
    generator: Generator,
    split: str,
    rows: list[dict[str, Any]],
    diversity: Optional[DiversityScorer],
) -> dict[str, Any]:
    output_path = args.out_dir / f"{model_name}_{split}_predictions.jsonl"
    metrics: list[dict[str, Any]] = []
    processed = 0

    with output_path.open("w", encoding="utf-8") as output:
        for index, row in enumerate(rows, 1):
            prompt = get_prompt(row)
            candidates = get_candidates(row)
            gold = get_gold(row)
            if not candidates or not gold or gold not in candidates:
                print(f"[WARN] skipping query {row.get('query_id')}: bad candidates/gold")
                continue

            raw_response = generator.generate(prompt)
            parsed = parse_prediction(raw_response, candidates)
            ranked = parsed["ranked_ids"]
            product_texts = extract_candidate_texts(prompt)
            diversity_score = diversity.score(ranked, product_texts) if diversity else None
            explanation = (
                judge_explainability(
                    prompt, raw_response, args.judge_model, args.ollama_url, args.judge_timeout
                )
                if args.judge_explainability
                else {"score": None, "reason": "", "error": None}
            )

            record_metrics = {
                "strict_valid": parsed["strict_valid"],
                "hit@1": hit_at_k(ranked, gold, 1),
                "hit@3": hit_at_k(ranked, gold, 3),
                "ndcg@3": ndcg_at_k(ranked, gold, 3),
                "diversity@3": diversity_score,
                "explainability": explanation["score"],
            }
            metrics.append(record_metrics)
            processed += 1
            output.write(
                json.dumps(
                    {
                        "query_id": row.get("query_id"),
                        "split": split,
                        "model": model_name,
                        "gold_product_id": gold,
                        "candidate_product_ids": candidates,
                        "predicted_ranking": ranked,
                        "predicted_top1": ranked[0] if ranked else None,
                        "strict_valid": parsed["strict_valid"],
                        "validation": parsed["validation"],
                        "parsed_from": parsed["parsed_from"],
                        "query_intent": parsed["query_intent"],
                        **{key: value for key, value in record_metrics.items() if key != "strict_valid"},
                        "explainability_reason": explanation["reason"],
                        "explainability_error": explanation["error"],
                        "raw_response": raw_response,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            output.flush()
            if index % 10 == 0:
                print(f"[{model_name}/{split}] {index}/{len(rows)}")

    valid_rows = [row for row in metrics if row["strict_valid"]]
    return {
        "model": model_name,
        "split": split,
        "num_requested": len(rows),
        "num_evaluated": processed,
        "num_strict_valid": len(valid_rows),
        "valid_ratio": len(valid_rows) / processed if processed else None,
        "hit@1": mean(row["hit@1"] for row in metrics),
        "hit@3": mean(row["hit@3"] for row in metrics),
        "ndcg@3": mean(row["ndcg@3"] for row in metrics),
        "valid_only_hit@1": mean(row["hit@1"] for row in valid_rows),
        "valid_only_hit@3": mean(row["hit@3"] for row in valid_rows),
        "valid_only_ndcg@3": mean(row["ndcg@3"] for row in valid_rows),
        "diversity@3": mean(row["diversity@3"] for row in metrics),
        "explainability": mean(row["explainability"] for row in metrics),
        "predictions_file": str(output_path.resolve()),
    }


def write_summaries(summaries: list[dict[str, Any]], out_dir: Path) -> None:
    json_path = out_dir / "summary_metrics.json"
    csv_path = out_dir / "summary_metrics.csv"
    json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    headers = list(summaries[0]) if summaries else []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved {json_path}")
    print(f"Saved {csv_path}")


def main() -> None:
    args = parse_args()
    args.adapter = args.adapter.resolve()
    args.prompt_file = args.prompt_file.resolve()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if "sft" in args.models and not (args.adapter / "adapter_config.json").exists():
        raise FileNotFoundError(f"SFT adapter not found: {args.adapter}")
    if not args.prompt_file.exists():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")

    random.seed(args.seed)
    set_seed(args.seed)
    all_rows = read_jsonl(args.prompt_file)
    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split in args.splits:
        selected = [row for row in all_rows if str(row.get("split", "")).lower() == split]
        split_rows[split] = selected[: args.max_examples] if args.max_examples else selected
        if not split_rows[split]:
            raise RuntimeError(f"No rows found for split {split!r}")
        print(f"Loaded {len(split_rows[split])} {split} examples")

    diversity = None if args.skip_diversity else DiversityScorer(
        args.embedding_model, args.local_files_only
    )
    summaries: list[dict[str, Any]] = []

    for model_name in args.models:
        adapter = args.adapter if model_name == "sft" else None
        print(f"\nLoading {model_name} model ({'adapter ' + str(adapter) if adapter else 'base'})")
        generator = Generator(args, adapter)
        for split in args.splits:
            summaries.append(
                evaluate(args, model_name, generator, split, split_rows[split], diversity)
            )
            write_summaries(summaries, args.out_dir)
        del generator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nFINAL SUMMARY")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
