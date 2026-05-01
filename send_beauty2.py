import os
import re
import json
import time
import random
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm
from pydantic import BaseModel, Field, ValidationError


# =========================================================
# Config
# =========================================================
INPUT_JSONL = "beauty_prompt_examples2.jsonl"
OUTPUT_JSONL = "beauty_sft_train3.jsonl"
FAILED_JSONL = "beauty_failed_examples3.jsonl"
SKIPPED_JSONL = "beauty_skipped_no_history3.jsonl"

MODEL_NAME = "gemma4:31b"
OLLAMA_URL = "http://localhost:11434/api/generate"

TOP_K_DEFAULT = 10
MAX_WORKERS = 1

# Retry config
MAX_API_RETRIES = 4
MAX_VALIDATION_REPAIRS = 1
BASE_BACKOFF_SECONDS = 1.5
MAX_BACKOFF_SECONDS = 20.0
JITTER_SECONDS = 0.7

# File flushing
SAVE_EVERY = 20

MAX_EXAMPLES = 15000
ONLY_SPLIT = "train"   # set to None for all
START_OFFSET = 0

# Keep model loaded in memory to avoid repeated load cost
KEEP_ALIVE = "30m"

# Generation options for Ollama
TEMPERATURE = 0.0
NUM_PREDICT = 100000

# Skip rows where prompt has no usable history
SKIP_NO_HISTORY = True


# =========================================================
# Pydantic output schema
# =========================================================
class RecommendationItem(BaseModel):
    rank: int = Field(description="1-based rank of the recommended item.")
    product_id: str = Field(description="An item id chosen only from the candidate list.")
    reason: str = Field(description="A short grounded explanation based on the prompt content.")


class RecommendationResponse(BaseModel):
    query_intent: List[str] = Field(
        description="1-3 concise inferred preferences or intents from the user's history."
    )
    recommendations: List[RecommendationItem] = Field(
        description="Top recommended items ranked from most to least suitable."
    )


# =========================================================
# Custom exception for better failed-file logging
# =========================================================
class GenerationFailure(Exception):
    def __init__(self, message: str, raw_response: str = "", error_kind: str = "unknown"):
        super().__init__(message)
        self.raw_response = raw_response
        self.error_kind = error_kind


# =========================================================
# Helpers
# =========================================================
def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARN] Skipping invalid JSONL line {line_no}: {e}")
    return rows


def already_done_ids(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "query_id" in obj:
                    done.add(obj["query_id"])
            except Exception:
                pass
    return done


def normalize_text(s: str) -> str:
    return (
        str(s)
        .replace("\u2028", " ")
        .replace("\u2029", " ")
        .replace("\r", " ")
        .strip()
    )


def strip_pad_tokens_from_old_prompt(prompt: str) -> str:
    """
    Backward-compatible cleaner for older prompt format only.
    Safe to call on enriched prompts; it will simply return the prompt unchanged.
    """
    pattern = r"(User History:\s*\n)(.*?)(\n\nCandidate Items:)"
    match = re.search(pattern, prompt, flags=re.DOTALL)

    if not match:
        return prompt

    history_block = match.group(2).strip()
    history_items = [item.strip() for item in history_block.split(",")]
    history_items = [item for item in history_items if item and item != "[PAD]"]

    cleaned_history = ", ".join(history_items)
    cleaned_prompt = prompt[:match.start(2)] + cleaned_history + prompt[match.end(2):]
    return cleaned_prompt


def sanitize_prompt(prompt: str) -> str:
    prompt = normalize_text(prompt)
    prompt = strip_pad_tokens_from_old_prompt(prompt)
    return prompt


def prompt_has_no_history(prompt: str) -> bool:
    return "[No history]" in prompt


def make_system_instruction(top_k_expected: int) -> str:
    return (
        "You are generating supervised fine-tuning targets for a recommendation model.\n"
        "Return valid compact JSON only.\n"
        "Follow the provided schema exactly.\n"
        "Choose items ONLY from the provided candidate list.\n"
        "Do not invent item IDs.\n"
        "Do not repeat item IDs.\n"
        "Ensure ranks are unique and sequential starting from 1.\n"
        f"Return exactly {top_k_expected} recommendations.\n"
        "Infer preferences from the user's history and metadata shown in the prompt.\n"
        "Prioritize relevance first, then diversity when appropriate.\n"
        "Each reason must be very short, at most 8 words.\n"
        "Do not pretty-print.\n"
        "Do not add markdown fences.\n"
        "Do not add any prose before or after the JSON."
    )


def validate_semantics(parsed: RecommendationResponse, candidate_ids: List[str], top_k_expected: int):
    candidate_set = set(candidate_ids)

    if len(parsed.query_intent) < 1 or len(parsed.query_intent) > 3:
        raise ValueError("query_intent must contain 1 to 3 items.")

    if len(parsed.recommendations) != top_k_expected:
        raise ValueError(
            f"Expected exactly {top_k_expected} recommendations, got {len(parsed.recommendations)}."
        )

    seen_ids = set()
    seen_ranks = set()

    for rec in parsed.recommendations:
        if rec.product_id not in candidate_set:
            raise ValueError(f"Invalid product_id not in candidate list: {rec.product_id}")

        if rec.product_id in seen_ids:
            raise ValueError(f"Duplicate product_id: {rec.product_id}")
        seen_ids.add(rec.product_id)

        if rec.rank in seen_ranks:
            raise ValueError(f"Duplicate rank: {rec.rank}")
        seen_ranks.add(rec.rank)

        if not rec.reason or not rec.reason.strip():
            raise ValueError(f"Empty reason for rank {rec.rank}")

    expected_ranks = list(range(1, len(parsed.recommendations) + 1))
    actual_ranks = [rec.rank for rec in parsed.recommendations]
    if actual_ranks != expected_ranks:
        raise ValueError(f"Ranks must be sequential starting at 1. Got {actual_ranks}")


def build_repair_prompt(original_prompt: str, previous_response_text: str, error_msg: str) -> str:
    return (
        f"{original_prompt}\n\n"
        "Your previous response was rejected.\n"
        f"Validation error: {error_msg}\n\n"
        "Return corrected valid compact JSON only.\n"
        "Do not include markdown fences.\n"
        "Do not include any prose before or after the JSON.\n"
        "Keep reasons very short.\n"
        f"Previous invalid response:\n{previous_response_text}"
    )


def extract_retry_delay_seconds(error_text: str) -> Optional[float]:
    patterns = [
        r"retry after[: ]+([0-9]*\.?[0-9]+)",
        r"please retry in\s+([0-9]*\.?[0-9]+)s",
    ]
    for pattern in patterns:
        m = re.search(pattern, error_text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


def is_transient_api_error(error_text: str) -> bool:
    transient_markers = [
        "429",
        "500",
        "502",
        "503",
        "504",
        "timed out",
        "timeout",
        "connection",
        "refused",
        "reset by peer",
        "temporarily",
        "unavailable",
    ]
    lowered = error_text.lower()
    return any(marker in lowered for marker in transient_markers)


def is_eof_json_error(error_text: str) -> bool:
    lowered = error_text.lower()
    return (
        "json_invalid" in lowered
        or "invalid json" in lowered
        or "eof while parsing" in lowered
    )


def sleep_with_backoff(attempt_index: int, error_text: str = ""):
    retry_after = extract_retry_delay_seconds(error_text)
    if retry_after is not None:
        sleep_s = retry_after + random.uniform(0, JITTER_SECONDS)
    else:
        sleep_s = min(
            BASE_BACKOFF_SECONDS * (2 ** attempt_index) + random.uniform(0, JITTER_SECONDS),
            MAX_BACKOFF_SECONDS,
        )
    time.sleep(sleep_s)


def call_ollama_once(
    prompt_text: str,
    system_instruction: str,
    schema_dict: dict,
) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt_text,
        "system": system_instruction,
        "format": schema_dict,
        "stream": False,
        "think": False,
        "keep_alive": KEEP_ALIVE,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": NUM_PREDICT,
        },
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    response.raise_for_status()

    data = response.json()
    if "response" not in data:
        raise RuntimeError(f"Ollama response missing 'response': {data}")

    return normalize_text(data["response"])


def call_model_with_retry(
    prompt_text: str,
    candidate_ids: List[str],
    top_k_expected: int,
) -> Tuple[RecommendationResponse, str]:
    system_instruction = make_system_instruction(top_k_expected)
    schema_dict = RecommendationResponse.model_json_schema()

    validation_repairs_used = 0
    api_retries_used = 0
    current_prompt = prompt_text
    last_bad_response = ""

    while True:
        try:
            raw_text = call_ollama_once(
                prompt_text=current_prompt,
                system_instruction=system_instruction,
                schema_dict=schema_dict,
            )

            parsed = RecommendationResponse.model_validate_json(raw_text)
            validate_semantics(parsed, candidate_ids, top_k_expected)
            return parsed, raw_text

        except (ValidationError, ValueError) as e:
            last_bad_response = raw_text if "raw_text" in locals() else ""
            err_msg = str(e)

            if validation_repairs_used >= MAX_VALIDATION_REPAIRS:
                raise GenerationFailure(
                    message=f"Validation failure: {err_msg}",
                    raw_response=last_bad_response,
                    error_kind="validation",
                )

            if is_eof_json_error(err_msg):
                current_prompt = prompt_text
            else:
                current_prompt = build_repair_prompt(
                    original_prompt=prompt_text,
                    previous_response_text=last_bad_response,
                    error_msg=err_msg,
                )

            validation_repairs_used += 1
            time.sleep(0.2 + random.uniform(0, 0.3))

        except Exception as e:
            err_text = repr(e)

            if not is_transient_api_error(err_text):
                raise GenerationFailure(
                    message=f"API failure: {err_text}",
                    raw_response=last_bad_response,
                    error_kind="api_non_transient",
                )

            if api_retries_used >= MAX_API_RETRIES:
                raise GenerationFailure(
                    message=f"API failure: {err_text}",
                    raw_response=last_bad_response,
                    error_kind="api_transient_exhausted",
                )

            sleep_with_backoff(api_retries_used, err_text)
            api_retries_used += 1


def process_row(row: dict) -> Tuple[str, dict]:
    query_id = row["query_id"]
    query = row.get("query", "")
    split = row.get("split", "")
    locale = row.get("product_locale", "")
    source = row.get("source", "")

    original_prompt = normalize_text(row["prompt"])
    prompt = sanitize_prompt(original_prompt)

    candidate_ids = row["candidate_product_ids"]
    top_k_expected = min(TOP_K_DEFAULT, len(candidate_ids))

    try:
        _parsed, raw_json = call_model_with_retry(
            prompt_text=prompt,
            candidate_ids=candidate_ids,
            top_k_expected=top_k_expected,
        )

        sft_record = {
            "query_id": query_id,
            "query": query,
            "split": split,
            "product_locale": locale,
            "source": source,
            "candidate_product_ids": candidate_ids,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                },
                {
                    "role": "assistant",
                    "content": raw_json
                }
            ]
        }
        return "success", sft_record

    except GenerationFailure as e:
        fail_record = {
            "query_id": query_id,
            "query": query,
            "split": split,
            "product_locale": locale,
            "source": source,
            "candidate_product_ids": candidate_ids,
            "original_prompt": original_prompt,
            "cleaned_prompt": prompt,
            "error": str(e),
            "error_kind": e.error_kind,
            "raw_response": e.raw_response,
        }
        return "failure", fail_record

    except Exception as e:
        fail_record = {
            "query_id": query_id,
            "query": query,
            "split": split,
            "product_locale": locale,
            "source": source,
            "candidate_product_ids": candidate_ids,
            "original_prompt": original_prompt,
            "cleaned_prompt": prompt,
            "error": str(e),
            "error_kind": "unexpected",
            "raw_response": "",
        }
        return "failure", fail_record


def append_jsonl(path: str, records: List[dict]):
    if not records:
        return
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_skipped_record(row: dict, reason: str) -> dict:
    return {
        "query_id": row.get("query_id"),
        "query": row.get("query", ""),
        "split": row.get("split", ""),
        "product_locale": row.get("product_locale", ""),
        "source": row.get("source", ""),
        "candidate_product_ids": row.get("candidate_product_ids", []),
        "prompt": normalize_text(row.get("prompt", "")),
        "error_kind": "skipped_no_history",
        "error": reason,
    }


def main():
    rows = load_jsonl(INPUT_JSONL)

    done_success = already_done_ids(OUTPUT_JSONL)
    done_skipped = already_done_ids(SKIPPED_JSONL)

    excluded_ids = done_success | done_skipped

    to_process = [r for r in rows if r.get("query_id") not in excluded_ids]

    if ONLY_SPLIT is not None:
        to_process = [r for r in to_process if r.get("split") == ONLY_SPLIT]

    if START_OFFSET > 0:
        to_process = to_process[START_OFFSET:]

    if MAX_EXAMPLES is not None:
        to_process = to_process[:MAX_EXAMPLES]

    skipped_buffer = []
    if SKIP_NO_HISTORY:
        filtered = []
        for row in to_process:
            prompt = sanitize_prompt(row.get("prompt", ""))
            if prompt_has_no_history(prompt):
                skipped_buffer.append(
                    build_skipped_record(
                        row,
                        "Prompt contains [No history]; skipped before model call."
                    )
                )
            else:
                filtered.append(row)
        to_process = filtered

    print(f"Loaded {len(rows)} prompt examples")
    print(f"Already completed: {len(done_success)}")
    print(f"Already skipped no-history: {len(done_skipped)}")
    print(f"Newly skipped no-history this run: {len(skipped_buffer)}")
    print(f"Will process now: {len(to_process)}")
    print(f"Using model: {MODEL_NAME}")
    print(f"Using workers: {MAX_WORKERS}")
    print(f"Ollama URL: {OLLAMA_URL}")

    append_jsonl(SKIPPED_JSONL, skipped_buffer)

    if not to_process:
        print("Nothing to process.")
        return

    out_buffer = []
    fail_buffer = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_row, row) for row in to_process]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating SFT targets"):
            status, record = future.result()

            if status == "success":
                out_buffer.append(record)
            else:
                fail_buffer.append(record)

            if len(out_buffer) >= SAVE_EVERY:
                append_jsonl(OUTPUT_JSONL, out_buffer)
                out_buffer = []

            if len(fail_buffer) >= SAVE_EVERY:
                append_jsonl(FAILED_JSONL, fail_buffer)
                fail_buffer = []

    append_jsonl(OUTPUT_JSONL, out_buffer)
    append_jsonl(FAILED_JSONL, fail_buffer)

    print("Done.")
    print(f"SFT records saved to: {OUTPUT_JSONL}")
    print(f"Failures saved to: {FAILED_JSONL}")
    print(f"Skipped no-history saved to: {SKIPPED_JSONL}")


if __name__ == "__main__":
    main()