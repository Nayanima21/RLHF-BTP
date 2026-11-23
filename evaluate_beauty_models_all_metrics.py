#!/usr/bin/env python
"""Paired Beauty evaluation: base / SFT / DPO on identical valid/test examples.

Five main measures: ValidRatio, Hit@1, NDCG@3, Diversity@3, Explainability.
Also records Hit@3 and strict-validity-adjusted ranking metrics.

Hardware: Quadro P5000 / Windows pi7; ONE quantized 4-bit NF4 base, optional
PEFT adapters. Model predictions are generated first, then the GPU model is
released before sentence-transformer diversity and Ollama Gemma scoring.

From C:\\Users\\Others\\Desktop\\reclaif:
  python evaluate_beauty_models_all_metrics.py --self-test
  python evaluate_beauty_models_all_metrics.py --preflight-only --splits valid --max-examples 100
  python evaluate_beauty_models_all_metrics.py --splits valid --max-examples 20 --models sft dpo --out-dir beauty_eval_smoke
  python evaluate_beauty_models_all_metrics.py --splits valid --max-examples 0 --models sft dpo --out-dir beauty_eval_full_valid
  python evaluate_beauty_models_all_metrics.py --phase score --splits valid --max-examples 0 --models sft dpo --out-dir beauty_eval_full_valid

Pass --dpo-adapter for your newly trained adapter. --phase all (the default)
finishes prediction before using Gemma; --phase predict or score separates them.
Each phase resumes from an append-only journal. To change prompts, adapters,
budgets, or scoring methodology, use a NEW --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent
BASE_MODEL = 'mistralai/Mistral-7B-Instruct-v0.3'
DEFAULT_PROMPTS = ROOT / 'git_folder' / 'RLHF-BTP' / 'beauty_prompt_examples2.jsonl'
DEFAULT_SFT = ROOT / 'mistral_beauty_sft_out4' / 'checkpoint-50'
DEFAULT_DPO = ROOT / 'dpo1_v2_rank_full' / 'final_train_adapter'
STRICT_EXTRA = """

Important:
- Return compact JSON only.
- Copy product_id values exactly from the candidate list.
- Do not shorten, modify, invent, or complete product_id values.
- Every candidate product_id must appear exactly once.
- The output is invalid if even one product_id character is wrong.
"""
ASIN_RE = re.compile(r'\bB[0-9A-Z]{9}\b')
CANDIDATE_BLOCK_RE = re.compile(r'\[Candidate Item \d+\]\s*(.*?)(?=\n\[Candidate Item \d+\]|\n\nTask:|\Z)', re.DOTALL)
METRICS = ('strict_valid', 'hit@1', 'ndcg@3', 'hit@3', 'strict_hit@1', 'strict_ndcg@3', 'strict_hit@3', 'diversity@3', 'explainability')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--sft-adapter', type=Path, default=DEFAULT_SFT)
    p.add_argument('--dpo-adapter', type=Path, default=DEFAULT_DPO)
    p.add_argument('--prompt-file', type=Path, default=DEFAULT_PROMPTS)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'beauty_eval_all_metrics')
    p.add_argument('--models', nargs='+', choices=('base', 'sft', 'dpo'), default=['sft', 'dpo'])
    p.add_argument('--splits', nargs='+', choices=('valid', 'test'), default=['valid'])
    p.add_argument('--max-examples', type=int, default=0, help='0 = all source rows from each split; >0 = first N, selected before screening')
    p.add_argument('--max-seq-tokens', type=int, default=7000, help='Conservative full sequence budget (prompt plus reserved generated tokens); no truncation')
    p.add_argument('--max-new-tokens', type=int, default=512, help='Maximum generated response tokens; must fit within max-seq-tokens')
    p.add_argument('--phase', choices=('all', 'predict', 'score'), default='all')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--allow-online', action='store_true', help='Allow model downloads if not cached; offline by default')
    p.add_argument('--no-strict-extra', action='store_true', help='Not recommended: differs from DPO training')
    p.add_argument('--skip-diversity', action='store_true', help='Do not compute semantic diversity')
    p.add_argument('--embedding-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--skip-explainability', action='store_true', help='Do not call Gemma for explainability')
    p.add_argument('--judge-model', default='gemma4:31b')
    p.add_argument('--ollama-url', default='http://localhost:11434/api/generate')
    p.add_argument('--judge-timeout', type=int, default=600)
    p.add_argument('--judge-num-predict', type=int, default=1024)
    p.add_argument('--judge-num-ctx', type=int, default=8192)
    p.add_argument('--judge-retries', type=int, default=1)
    p.add_argument('--judge-history-items', type=int, default=5)
    p.add_argument('--judge-review-chars', type=int, default=420)
    p.add_argument('--judge-product-chars', type=int, default=220)
    p.add_argument('--bootstrap-replicates', type=int, default=1000)
    return p.parse_args()


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8-sig') as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f'Invalid JSONL: {path}, line {i}: {exc}') from exc
            if not isinstance(row, dict):
                raise ValueError(f'Expected an object: {path}, line {i}')
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def get_prompt(row: dict[str, Any]) -> str:
    for key in ('cleaned_prompt', 'original_prompt', 'prompt', 'input'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError('No usable prompt')


def get_candidates(row: dict[str, Any]) -> list[str]:
    for key in ('candidate_product_ids', 'candidate_ids', 'candidates', 'candidate_asins'):
        v = row.get(key)
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
    return []


def get_gold(row: dict[str, Any]) -> Optional[str]:
    for key in ('target_product_id', 'ground_truth_product_id', 'gold_product_id',
                'label_product_id', 'answer_product_id', 'next_item_id', 'next_product_id',
                'positive_product_id', 'target', 'label', 'answer', 'gold'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for sub in ('product_id', 'item_id', 'asin', 'target_product_id'):
                nested = value.get(sub)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return None


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    cleaned = re.sub(r'^```(?:json)?\s*', '', text.strip())
    cleaned = re.sub(r'\s*```$', '', cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    start, end = cleaned.find('{'), cleaned.rfind('}')
    if 0 <= start < end:
        try:
            obj = json.loads(cleaned[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except ValueError:
            pass
    return None


def parse_prediction(text: str, candidates: list[str]) -> dict[str, Any]:
    """Preserve original evaluator's relaxed JSON parser and strict schema checks.

    Exploratory Hit/NDCG use the extracted sequence; strict variants assign 0
    to any invalid response. We never insert a missing product or change ranks.
    """
    cset = set(candidates)
    obj = extract_json_object(text)
    raw_ids: list[str] = []
    ranked_ids: list[str] = []
    ranks: list[int] = []
    reasons: list[str] = []
    intents: list[str] = []
    if obj is not None:
        raw_intents = obj.get('query_intent')
        if isinstance(raw_intents, list):
            intents = [str(x).strip() for x in raw_intents if str(x).strip()]
        recs = obj.get('recommendations')
        if isinstance(recs, list):
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                product_id = next((rec[k].strip() for k in ('product_id', 'item_id', 'asin', 'id')
                                   if isinstance(rec.get(k), str) and rec[k].strip()), None)
                if product_id:
                    raw_ids.append(product_id)
                    if product_id in cset and product_id not in ranked_ids:
                        ranked_ids.append(product_id)
                if type(rec.get('rank')) is int:
                    ranks.append(rec['rank'])
                if isinstance(rec.get('reason'), str):
                    reasons.append(rec['reason'].strip())
    parsed_from = 'json'
    if obj is None or not raw_ids:
        parsed_from = 'fallback'
        raw_ids = ASIN_RE.findall(text)
        ranked_ids = []
        for product_id in raw_ids:
            if product_id in cset and product_id not in ranked_ids:
                ranked_ids.append(product_id)
    n = len(candidates)
    checks = {
        'json_schema_valid': obj is not None and isinstance(obj.get('recommendations'), list),
        'ids_valid': len(raw_ids) == n and len(set(raw_ids)) == n and set(raw_ids) == cset,
        'ranks_valid': ranks == list(range(1, n + 1)),
        'reasons_valid': len(reasons) == n and all(reasons),
        'intent_valid': 1 <= len(intents) <= 3,
    }
    return {
        'parsed_from': parsed_from,
        'ranked_ids': ranked_ids,
        'raw_product_ids': raw_ids,
        'query_intent': intents,
        'strict_valid': all(checks.values()),
        'validation': checks,
    }


def hit_at_k(ranked: list[str], gold: str, k: int) -> float:
    return float(gold in ranked[:k])


def ndcg_at_k(ranked: list[str], gold: str, k: int) -> float:
    if gold not in ranked[:k]:
        return 0.0
    return 1.0 / math.log2(ranked[:k].index(gold) + 2)


def mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def extract_candidate_texts(prompt: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for block in CANDIDATE_BLOCK_RE.findall(prompt):
        match = re.search(r'^item_id:\s*(\S+)', block, re.MULTILINE)
        if not match:
            continue
        parts = []
        for field in ('title', 'store', 'brand', 'features', 'description'):
            value = re.search(rf'^{field}:\s*(.*)$', block, re.MULTILINE)
            if value and value.group(1).strip() not in ('', '[missing]'):
                parts.append(value.group(1).strip())
        result[match.group(1)] = ' | '.join(parts) or match.group(1)
    return result


class DiversityScorer:
    def __init__(self, model_name: str, offline: bool) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError('Install sentence-transformers to calculate Diversity@3') from exc
        try:
            self.model = SentenceTransformer(model_name, device='cpu', local_files_only=offline)
        except Exception as exc:
            raise RuntimeError('Cannot load the embedding model. Cache it first or use --allow-online / --skip-diversity.') from exc
        # Text hash, NOT ASIN: identical product IDs might have different text across examples.
        self.cache: dict[str, Any] = {}

    def score(self, ranked: list[str], texts: dict[str, str]) -> Optional[float]:
        ids = ranked[:3]
        if len(ids) < 2 or any(x not in texts for x in ids):
            return None
        keys = [sha256_text(texts[pid]) for pid in ids]
        missing: dict[str, str] = {k: texts[pid] for k, pid in zip(keys, ids) if k not in self.cache}
        if missing:
            import numpy as np  # Used only when scorer requested.
            emb = self.model.encode(list(missing.values()), normalize_embeddings=True, convert_to_numpy=True)
            for k, v in zip(missing, emb):
                self.cache[k] = np.asarray(v, dtype=float)
        distances = [1.0 - float(self.cache[keys[i]] @ self.cache[keys[j]])
                     for i in range(len(ids)) for j in range(i + 1, len(ids))]
        return sum(distances) / len(distances)


def trim(s: Any, n: int) -> str:
    text = re.sub(r'\s+', ' ', s).strip() if isinstance(s, str) else ''
    return text if len(text) <= n else text[:n].rstrip() + ' [excerpt]'


def parse_prompt_sections(prompt: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    def fields(block: str) -> dict[str, str]:
        pairs = {}
        for line in block.splitlines():
            m = re.match(r'^([a-z][a-z_0-9]*):\s*(.*)$', line.strip())
            if m:
                pairs[m.group(1)] = m.group(2).strip()
        return pairs
    history = []
    for m in re.finditer(r'(?ms)^\[History Item (\d+)\]\s*\n(.*?)(?=^\[History Item \d+\]|^Candidate items:|\Z)', prompt):
        item = fields(m.group(2))
        item['position'] = m.group(1)
        history.append(item)
    candidates = []
    for m in re.finditer(r'(?ms)^\[Candidate Item (\d+)\]\s*\n(.*?)(?=^\[Candidate Item \d+\]|^Task:|\Z)', prompt):
        item = fields(m.group(2))
        item['position'] = m.group(1)
        candidates.append(item)
    return history, candidates


def make_explanation_context(prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    history, candidates = parse_prompt_sections(prompt)
    return {
        'total_history_items': len(history),
        'recent_purchase_history': [{
            'position': h.get('position'),
            'item_id': h.get('item_id'),
            'title': trim(h.get('title'), 180),
            'brand': trim(h.get('brand'), 80),
            'rating': h.get('user_rating'),
            'review_title': trim(h.get('user_review_title'), 140),
            'review': trim(h.get('user_review_text'), args.judge_review_chars),
        } for h in history[-args.judge_history_items:]],
        'candidate_product_details': [{
            'position': c.get('position'),
            'item_id': c.get('item_id'),
            'title': trim(c.get('title'), 180),
            'brand': trim(c.get('brand'), 80),
            'features': trim(c.get('features'), args.judge_product_chars),
            'description': trim(c.get('description'), args.judge_product_chars),
        } for c in candidates],
    }


def explanation_prompt(prompt: str, response: str, args: argparse.Namespace) -> str:
    context = make_explanation_context(prompt, args)
    # This context remains compact enough for Gemma 8k tokens and contains NO gold label.
    return (
        'You are evaluating EXPLAINABILITY of a Beauty recommendation response.\n'
        'Score from 1 to 100 using ONLY these criteria:\n'
        '1. Inferred preferences reflect the customer purchase history.\n'
        '2. Every recommendation has a clear, specific, product-grounded reason.\n'
        '3. Reasons explain connections between the items and the customer needs.\n'
        'Do not score predictive ranking accuracy or whether the hidden next purchase was found.\n'
        'Be consistent across models: a vague/generic explanation should receive a lower score.\n'
        'If the response is incomplete or has missing explanations, penalize that.\n'
        'Return compact JSON only: {"score": 1, "reason": "short justification"}.\n'
        'TASK CONTEXT (history and candidates, with NO ground truth):\n'
        + json.dumps(context, ensure_ascii=False)
        + '\nMODEL RESPONSE:\n' + response
    )


def check_ollama_ready(args: argparse.Namespace) -> None:
    parsed = urllib.parse.urlsplit(args.ollama_url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise ValueError(f'Invalid Ollama URL: {args.ollama_url}')
    url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, '/api/tags', '', ''))
    with urllib.request.urlopen(url, timeout=min(30, args.judge_timeout)) as f:
        data = json.loads(f.read().decode('utf-8'))
    names = {str(x.get('name', x.get('model'))) for x in data.get('models', []) if isinstance(x, dict)}
    if args.judge_model not in names:
        raise RuntimeError(f'Ollama model {args.judge_model!r} not found; available: {sorted(names)}')
    print(f'Gemma judge available: {args.judge_model}', flush=True)


def judge_explainability(prompt: str, response: str, args: argparse.Namespace) -> dict[str, Any]:
    query = explanation_prompt(prompt, response, args)
    payload = {'model': args.judge_model, 'prompt': query, 'stream': False, 'format': 'json',
               'think': False, 'options': {'temperature': 0.0, 'num_predict': args.judge_num_predict,
                                          'num_ctx': args.judge_num_ctx}, 'keep_alive': '30m'}
    req = urllib.request.Request(args.ollama_url,
                                 data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    last = None
    for attempt in range(args.judge_retries + 1):
        diag = {'attempt': attempt + 1}
        try:
            with urllib.request.urlopen(req, timeout=args.judge_timeout) as f:
                body = f.read()
            if not body.strip():
                raise ValueError('Empty Ollama HTTP body')
            outer = json.loads(body.decode('utf-8'))
            if not isinstance(outer, dict):
                raise ValueError('Invalid Ollama response envelope')
            raw = outer.get('response', '')
            diag.update({'done_reason': outer.get('done_reason'), 'eval_count': outer.get('eval_count'),
                         'prompt_eval_count': outer.get('prompt_eval_count'),
                         'thinking_chars': len(str(outer.get('thinking') or '')),
                         'response_chars': len(raw) if isinstance(raw, str) else None})
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f'Empty Gemma response: {diag}')
            result = extract_json_object(raw)
            if not isinstance(result, dict):
                raise ValueError(f'Gemma returned invalid JSON: {raw[:200]!r}')
            value = result.get('score')
            if type(value) not in (int, float) or not math.isfinite(float(value)) or not 1 <= value <= 100:
                raise ValueError(f'Gemma returned invalid score: {value!r}')
            return {'score': float(value), 'reason': trim(result.get('reason', ''), 500),
                    'error': None, 'diagnostics': diag}
        except urllib.error.HTTPError as exc:
            msg = f'HTTP {exc.code}: {exc.read().decode("utf-8", errors="replace")[:300]}'
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, TypeError) as exc:
            msg = str(exc)
        last = {'score': None, 'reason': '', 'error': msg, 'diagnostics': diag}
    return last or {'score': None, 'reason': '', 'error': 'unknown', 'diagnostics': {}}


def manifest_config(args: argparse.Namespace) -> dict[str, Any]:
    # Only run-invariant settings. --phase and --preflight-only may change on resume.
    result = {
        'schema_version': 1,
        'prompt_file_sha256': sha256_file(args.prompt_file),
        'base_model': args.base_model,
        'models': args.models,
        'splits': args.splits,
        'max_examples': args.max_examples,
        'max_seq_tokens': args.max_seq_tokens,
        'max_new_tokens': args.max_new_tokens,
        'seed': args.seed,
        'strict_extra': not args.no_strict_extra,
        'diversity_enabled': not args.skip_diversity,
        'embedding_model': args.embedding_model,
        'explainability_enabled': not args.skip_explainability,
        'judge_model': args.judge_model,
        'judge_url': args.ollama_url,
        'judge_num_predict': args.judge_num_predict,
        'judge_num_ctx': args.judge_num_ctx,
        'judge_history_items': args.judge_history_items,
        'judge_review_chars': args.judge_review_chars,
        'judge_product_chars': args.judge_product_chars,
        'judge_rubric_version': 'v1_history_grounding',
        'quantization': 'nf4_fp16_4bit',
    }
    if 'sft' in args.models:
        result['sft_adapter'] = str(args.sft_adapter.resolve())
        result['sft_adapter_config_sha256'] = sha256_file(args.sft_adapter / 'adapter_config.json')
    if 'dpo' in args.models:
        result['dpo_adapter'] = str(args.dpo_adapter.resolve())
        result['dpo_adapter_config_sha256'] = sha256_file(args.dpo_adapter / 'adapter_config.json')
    return result


def make_eval_cohort(args: argparse.Namespace, tokenizer: Any) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    all_rows = read_jsonl(args.prompt_file)
    groups: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {}
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for split in args.splits:
        matching = [r for r in all_rows if str(r.get('split', '')).lower() == split]
        if not matching:
            raise ValueError(f'No examples in split={split}')
        selected = matching[:args.max_examples] if args.max_examples else matching
        allowed = []
        seen: set[str] = set()
        for row in selected:
            qid = row.get('query_id')
            if qid is None:
                raise ValueError('A query lacks query_id')
            key = str(qid)
            if key in seen:
                raise ValueError(f'Duplicate query ID in {split}: {qid}')
            seen.add(key)
            candidates, gold = get_candidates(row), get_gold(row)
            if len(candidates) != 10 or len(set(candidates)) != 10 or not gold or gold not in candidates:
                excluded.append({'split': split, 'query_id': qid, 'reason': 'bad_candidate_list_or_gold'})
                continue
            prompt = get_prompt(row)
            # Training and generation used this exact strict extra; no hidden gold.
            if not args.no_strict_extra and STRICT_EXTRA.strip() not in prompt:
                prompt += STRICT_EXTRA
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                                     tokenize=False, add_generation_prompt=True)
            input_ids = tokenizer(rendered, add_special_tokens=False, truncation=False)['input_ids']
            n = len(input_ids)
            # Reserve ALL 512 generated tokens: no truncation, full response budget.
            if n + args.max_new_tokens > args.max_seq_tokens:
                excluded.append({'split': split, 'query_id': qid,
                                 'reason': 'exceeds_combined_sequence_budget', 'input_tokens': n,
                                 'reserved_output_tokens': args.max_new_tokens})
                continue
            item = {'query_id': qid, 'split': split, 'prompt': prompt,
                    'prompt_hash': sha256_text(prompt), 'input_ids': input_ids,
                    'input_tokens': n, 'candidates': candidates, 'gold': gold}
            allowed.append(item)
            included.append({'query_id': qid, 'split': split, 'prompt_hash': item['prompt_hash'],
                             'input_tokens': n, 'gold_product_id': gold})
        report[split] = {'source_rows': len(matching), 'requested_rows': len(selected),
                         'eligible_rows': len(allowed), 'excluded_rows': len(selected) - len(allowed),
                         'min_input_tokens': min((r['input_tokens'] for r in allowed), default=None),
                         'max_input_tokens': max((r['input_tokens'] for r in allowed), default=None)}
        groups[split] = allowed
        if not allowed:
            raise ValueError(f'No eligible rows in {split} at full budget {args.max_seq_tokens}')
    # Rebuildable, safe to overwrite these deterministic reports on resume.
    with (args.out_dir / 'evaluation_manifest.jsonl').open('w', encoding='utf-8') as f:
        for r in included:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with (args.out_dir / 'excluded_examples.jsonl').open('w', encoding='utf-8') as f:
        for r in excluded:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    save_json(args.out_dir / 'input_preflight.json', report)
    return groups, report


def prediction_metrics(response: str, candidates: list[str], gold: str) -> dict[str, Any]:
    parsed = parse_prediction(response, candidates)
    ranking = parsed['ranked_ids']
    strict = parsed['strict_valid']
    h1 = hit_at_k(ranking, gold, 1)
    h3 = hit_at_k(ranking, gold, 3)
    ndcg = ndcg_at_k(ranking, gold, 3)
    return {
        'strict_valid': strict, 'valid_ratio': float(strict),
        'hit@1': h1, 'hit@3': h3, 'ndcg@3': ndcg,
        'strict_hit@1': h1 if strict else 0.0,
        'strict_hit@3': h3 if strict else 0.0,
        'strict_ndcg@3': ndcg if strict else 0.0,
        'validation': parsed['validation'], 'parsed_from': parsed['parsed_from'],
        'predicted_ranking': ranking, 'predicted_top1': ranking[0] if ranking else None,
        'query_intent': parsed['query_intent'],
    }


def load_unique_predictions(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return output
    for r in read_jsonl(path):
        k = str(r['query_id'])
        if k in output:
            raise ValueError(f'Duplicate query_id in prediction journal: {path}, {k}')
        output[k] = r
    return output


def load_latest_scores(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    if path.exists():
        for r in read_jsonl(path):
            output[str(r['query_id'])] = r  # Explicit retries may create later attempts.
    return output


def summary_for(model: str, split: str, items: list[dict[str, Any]],
                predictions: dict[str, dict[str, Any]], scores: dict[str, dict[str, Any]],
                args: argparse.Namespace) -> dict[str, Any]:
    rows = []
    for item in items:
        p = predictions.get(str(item['query_id']))
        if p is None:
            continue
        scored = scores.get(str(item['query_id']), {})
        rows.append({**p, **{
            'diversity@3': scored.get('diversity@3'),
            'explainability': scored.get('explainability'),
        }})
    result = {
        'model': model, 'split': split,
        'requested_eligible': len(items), 'num_evaluated': len(rows),
        'num_valid': sum(bool(r['strict_valid']) for r in rows),
        'ValidRatio': mean([float(r['strict_valid']) for r in rows]),
        'Hit@1': mean([float(r['hit@1']) for r in rows]),
        'NDCG@3': mean([float(r['ndcg@3']) for r in rows]),
        'Diversity@3': mean([float(r['diversity@3']) for r in rows if r['diversity@3'] is not None]),
        'Explainability': mean([float(r['explainability']) for r in rows if r['explainability'] is not None]),
        'hit@3': mean([float(r['hit@3']) for r in rows]),
        'strict_hit@1': mean([float(r['strict_hit@1']) for r in rows]),
        'strict_ndcg@3': mean([float(r['strict_ndcg@3']) for r in rows]),
        'strict_hit@3': mean([float(r['strict_hit@3']) for r in rows]),
        'diversity_scored': sum(r['diversity@3'] is not None for r in rows),
        'explainability_scored': sum(r['explainability'] is not None for r in rows),
        'explainability_errors': sum(bool(scores.get(str(r['query_id']), {}).get('explainability_error')) for r in rows),
        'missing_json_eos': sum(not r.get('eos_terminated', False) for r in rows),
    }
    return result


def write_summaries(out: Path, summaries: list[dict[str, Any]]) -> None:
    save_json(out / 'summary_metrics.json', summaries)
    headers = list(summaries[0]) if summaries else []
    with (out / 'summary_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(summaries)


def paired_ci(diffs: list[float], seed: int, reps: int) -> Optional[list[float]]:
    if len(diffs) < 2 or reps < 2:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    sims = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return [sims[round(.025 * (reps - 1))], sims[round(.975 * (reps - 1))]]


def pairwise_reports(args: argparse.Namespace, groups: dict[str, list[dict[str, Any]]]) -> None:
    for split, items in groups.items():
        for m1idx in range(len(args.models)):
            for m2idx in range(m1idx + 1, len(args.models)):
                left, right = args.models[m1idx], args.models[m2idx]
                p1 = load_unique_predictions(args.out_dir / f'{left}_{split}_predictions.jsonl')
                p2 = load_unique_predictions(args.out_dir / f'{right}_{split}_predictions.jsonl')
                s1 = load_latest_scores(args.out_dir / f'{left}_{split}_scores.jsonl')
                s2 = load_latest_scores(args.out_dir / f'{right}_{split}_scores.jsonl')
                pair: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]] = []
                for item in items:
                    q = str(item['query_id'])
                    if q not in p1 or q not in p2:
                        continue
                    pair.append((p1[q], p2[q], s1.get(q, {}), s2.get(q, {})))
                if not pair:
                    continue
                report = {'split': split, 'left': left, 'right': right,
                          'paired_examples': len(pair), 'eligible_examples': len(items), 'metrics': {}}
                field_mapping = {
                    'ValidRatio': ('strict_valid', False),
                    'Hit@1': ('hit@1', False),
                    'NDCG@3': ('ndcg@3', False),
                    'Diversity@3': ('diversity@3', True),
                    'Explainability': ('explainability', True),
                    'strict_hit@1': ('strict_hit@1', False),
                    'strict_ndcg@3': ('strict_ndcg@3', False),
                }
                for label, (key, from_scores) in field_mapping.items():
                    deltas: list[float] = []
                    left_values: list[float] = []
                    right_values: list[float] = []
                    for lpred, rpred, lscore, rscore in pair:
                        l, r = (lscore, rscore) if from_scores else (lpred, rpred)
                        if l.get(key) is None or r.get(key) is None:
                            continue
                        a = float(l[key]); b = float(r[key])
                        left_values.append(a); right_values.append(b); deltas.append(b-a)
                    report['metrics'][label] = {
                        'paired_scored': len(deltas),
                        f'{left}_mean': mean(left_values), f'{right}_mean': mean(right_values),
                        f'{right}_minus_{left}': mean(deltas),
                        f'{right}_wins': sum(d > 1e-10 for d in deltas),
                        f'{left}_wins': sum(d < -1e-10 for d in deltas),
                        'ties': sum(abs(d) <= 1e-10 for d in deltas),
                        'bootstrap_95pct_CI': paired_ci(deltas, args.seed, args.bootstrap_replicates),
                    }
                save_json(args.out_dir / f'paired_{left}_vs_{right}_{split}.json', report)


def update_reports(args: argparse.Namespace, groups: dict[str, list[dict[str, Any]]]) -> None:
    summaries = []
    for model in args.models:
        for split, items in groups.items():
            p = load_unique_predictions(args.out_dir / f'{model}_{split}_predictions.jsonl')
            s = load_latest_scores(args.out_dir / f'{model}_{split}_scores.jsonl')
            summaries.append(summary_for(model, split, items, p, s, args))
    write_summaries(args.out_dir, summaries)
    pairwise_reports(args, groups)
    print('\nCURRENT SUMMARY:', flush=True)
    for r in summaries:
        print(f"{r['model']:5s} / {r['split']:5s} n={r['num_evaluated']:4d} "
              f"ValidRatio={r['ValidRatio']} Hit@1={r['Hit@1']} "
              f"NDCG@3={r['NDCG@3']} Diversity={r['Diversity@3']} "
              f"Explainability={r['Explainability']}", flush=True)


def predict_phase(args: argparse.Namespace, groups: dict[str, list[dict[str, Any]]]) -> None:
    todo = []
    for model_name in args.models:
        for split, items in groups.items():
            file = args.out_dir / f'{model_name}_{split}_predictions.jsonl'
            previous = load_unique_predictions(file)
            expected = {str(item['query_id']): item for item in items}
            for q, prior in previous.items():
                if q not in expected or prior.get('prompt_hash') != expected[q]['prompt_hash'] or prior.get('gold_product_id') != expected[q]['gold']:
                    raise RuntimeError(f'Prediction resume mismatch: {model_name}/{split}/{q}')
            for item in items:
                if str(item['query_id']) not in previous:
                    todo.append((model_name, split, item))
    if not todo:
        print('All requested predictions are already saved. Skipping Mistral load.', flush=True)
        return
    if not args.allow_online:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed
        import bitsandbytes  # noqa: F401
    except Exception as exc:
        raise RuntimeError('Requires pi7 with torch, transformers, bitsandbytes and PEFT') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for 4-bit Mistral generation')
    set_seed(args.seed)
    print('Loading one 4-bit NF4 Mistral for all requested models...', flush=True)
    qconfig = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=qconfig,
            torch_dtype=torch.float16, device_map={'': 0}, low_cpu_mem_usage=True,
            local_files_only=not args.allow_online)
    # Adding LoRA adapters once avoids repeated 9-minute base model loading.
    if 'sft' in args.models:
        model = PeftModel.from_pretrained(model, str(args.sft_adapter), adapter_name='sft_eval', is_trainable=False)
    if 'dpo' in args.models:
        if isinstance(model, PeftModel):
            model.load_adapter(str(args.dpo_adapter), adapter_name='dpo_eval', is_trainable=False)
        else:
            model = PeftModel.from_pretrained(model, str(args.dpo_adapter), adapter_name='dpo_eval', is_trainable=False)
    model.eval()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=False, local_files_only=not args.allow_online)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for model_name in args.models:
        if model_name == 'sft':
            model.set_adapter('sft_eval')
        elif model_name == 'dpo':
            model.set_adapter('dpo_eval')
        model.eval()
        for split, items in groups.items():
            out = args.out_dir / f'{model_name}_{split}_predictions.jsonl'
            old = load_unique_predictions(out)
            print(f'{model_name}/{split}: {len(old)} saved, {len(items) - len(old)} pending', flush=True)
            with out.open('a', encoding='utf-8') as f:
                for i, item in enumerate(items, 1):
                    q = str(item['query_id'])
                    if q in old:
                        continue
                    inp = torch.tensor([item['input_ids']], dtype=torch.long, device='cuda:0')
                    try:
                        ctx = model.disable_adapter() if model_name == 'base' and isinstance(model, PeftModel) else nullcontext()
                        with torch.inference_mode(), ctx:
                            generated = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp),
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False, num_beams=1,
                                eos_token_id=tok.eos_token_id,
                                pad_token_id=tok.pad_token_id,
                                use_cache=True)
                    except torch.cuda.OutOfMemoryError as exc:
                        raise RuntimeError(f'CUDA OOM for {model_name}/{split} query={q}. Saved rows can resume.') from exc
                    new_ids = generated[0, inp.shape[1]:].tolist()
                    response = tok.decode(new_ids, skip_special_tokens=True).strip()
                    eos = bool(new_ids and new_ids[-1] == tok.eos_token_id)
                    metrics = prediction_metrics(response, item['candidates'], item['gold'])
                    record = {'query_id': item['query_id'], 'split': split, 'model': model_name,
                              'prompt_hash': item['prompt_hash'], 'gold_product_id': item['gold'],
                              'candidate_product_ids': item['candidates'], 'input_tokens': item['input_tokens'],
                              'generated_tokens': len(new_ids), 'eos_terminated': eos,
                              'raw_response': response, 'response_sha256': sha256_text(response),
                              **metrics}
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                    f.flush()
                    old[q] = record
                    if i % 10 == 0 or i == len(items):
                        print(f'[{model_name}/{split}] {i}/{len(items)} valid={metrics["strict_valid"]} tokens={len(new_ids)}', flush=True)
            # Write preliminary structural metrics immediately.
            update_reports(args, groups)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('Mistral unloaded before Diversity / Gemma scoring.', flush=True)


def score_phase(args: argparse.Namespace, groups: dict[str, list[dict[str, Any]]]) -> None:
    if args.skip_diversity and args.skip_explainability:
        print('Both optional scores disabled; nothing to score.', flush=True)
        return
    for model_name in args.models:
        for split, items in groups.items():
            preds = load_unique_predictions(args.out_dir / f'{model_name}_{split}_predictions.jsonl')
            if any(str(item['query_id']) not in preds for item in items):
                raise RuntimeError(f'Missing predictions for {model_name}/{split}; complete --phase predict first.')
    if not args.skip_explainability:
        check_ollama_ready(args)
    diversity = None
    if not args.skip_diversity:
        print('Loading sentence-transformers embeddings on CPU...', flush=True)
        diversity = DiversityScorer(args.embedding_model, offline=not args.allow_online)
    for model_name in args.models:
        for split, items in groups.items():
            pmap = load_unique_predictions(args.out_dir / f'{model_name}_{split}_predictions.jsonl')
            score_path = args.out_dir / f'{model_name}_{split}_scores.jsonl'
            scores = load_latest_scores(score_path)
            print(f'Scoring {model_name}/{split} ...', flush=True)
            for i, item in enumerate(items, 1):
                q = str(item['query_id'])
                p = pmap[q]
                prior = scores.get(q)
                if prior is not None and (prior.get('response_sha256') != p['response_sha256'] or
                                          prior.get('prompt_hash') != item['prompt_hash']):
                    raise RuntimeError(f'Score resume mismatch: {model_name}/{split}/{q}')
                # Retry failed judge scoring on subsequent runs. Valid successes never repeat.
                need_div = not args.skip_diversity and (prior is None or prior.get('diversity_done') is not True)
                need_judge = not args.skip_explainability and (prior is None or prior.get('explainability') is None)
                if not need_div and not need_judge:
                    continue
                diversity_score = prior.get('diversity@3') if prior else None
                if need_div:
                    diversity_score = diversity.score(p['predicted_ranking'], extract_candidate_texts(item['prompt']))
                expl = {'score': prior.get('explainability') if prior else None,
                        'reason': prior.get('explainability_reason', '') if prior else '',
                        'error': prior.get('explainability_error') if prior else None,
                        'diagnostics': prior.get('explainability_diagnostics') if prior else None}
                if need_judge:
                    expl = judge_explainability(item['prompt'], p['raw_response'], args)
                record = {
                    'query_id': item['query_id'], 'split': split, 'model': model_name,
                    'response_sha256': p['response_sha256'], 'prompt_hash': item['prompt_hash'],
                    'diversity@3': diversity_score,
                    'diversity_done': prior.get('diversity_done', False) or need_div if prior else bool(need_div),
                    'explainability': expl['score'],
                    'explainability_reason': expl['reason'],
                    'explainability_error': expl['error'],
                    'explainability_diagnostics': expl['diagnostics'],
                }
                append_jsonl(score_path, record)
                scores[q] = record
                if i % 10 == 0 or i == len(items):
                    print(f'[{model_name}/{split} scores] {i}/{len(items)} '
                          f'diversity={record["diversity@3"]} explainability={record["explainability"]}', flush=True)
            update_reports(args, groups)


def self_test() -> None:
    cids = [f'B{i:09d}' for i in range(10)]
    rec = {'query_intent': ['moisturizer'], 'recommendations': [
        {'rank': i+1, 'product_id': cid, 'reason': f'reason {i}'} for i, cid in enumerate(cids)]}
    raw = json.dumps(rec)
    p = parse_prediction(raw, cids)
    assert p['strict_valid'] and p['ranked_ids'] == cids
    assert hit_at_k(cids, cids[0], 1) == 1
    assert ndcg_at_k(cids, cids[2], 3) == .5
    rec['recommendations'][0]['product_id'] = 'INVALID'
    assert not parse_prediction(json.dumps(rec), cids)['strict_valid']
    fake_prompt = ('User interaction history (oldest to newest):\n'
                   '[History Item 1]\nitem_id: B123456789\ntitle: Lotion\nuser_review_text: nice\n'
                   'Candidate items:\n[Candidate Item 1]\nitem_id: B000000000\ntitle: Cream\n'
                   'Task:\nRank items')
    h, c = parse_prompt_sections(fake_prompt)
    assert len(h) == 1 and len(c) == 1
    assert 'B000000000' in extract_candidate_texts(fake_prompt)
    assert all('gold' not in k for k in make_explanation_context(fake_prompt, argparse.Namespace(
        judge_history_items=5, judge_review_chars=420, judge_product_chars=220)))
    print('SELF-TEST PASSED: metrics, JSON validation, history extraction, candidate descriptions')


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if len(set(args.models)) != len(args.models) or len(set(args.splits)) != len(args.splits):
        raise ValueError('Duplicate --models or --splits not allowed')
    if args.max_examples < 0 or args.max_seq_tokens < 512 or args.max_new_tokens < 1 or args.max_new_tokens >= args.max_seq_tokens:
        raise ValueError('Bad token budget. Set --max-seq-tokens 7000 --max-new-tokens 512.')
    if args.judge_retries < 0 or args.judge_num_predict < 32:
        raise ValueError('Invalid judge parameters')
    args.prompt_file = args.prompt_file.resolve()
    args.sft_adapter = args.sft_adapter.resolve()
    args.dpo_adapter = args.dpo_adapter.resolve()
    args.out_dir = args.out_dir.resolve()
    if not args.prompt_file.is_file():
        raise FileNotFoundError(args.prompt_file)
    for name, ap in (('SFT', args.sft_adapter), ('DPO', args.dpo_adapter)):
        if name.lower() in args.models and not (ap / 'adapter_config.json').is_file():
            raise FileNotFoundError(f'{name} adapter missing: {ap}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.allow_online:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    config = manifest_config(args)
    config_file = args.out_dir / 'run_config.json'
    if config_file.exists():
        prior = json.loads(config_file.read_text(encoding='utf-8'))
        if config != prior:
            raise RuntimeError('Run settings changed. Use a new --out-dir for a new evaluation.')
    else:
        if list(args.out_dir.glob('*_predictions.jsonl')) or list(args.out_dir.glob('*_scores.jsonl')):
            raise RuntimeError('Existing output data without run_config.json; use another --out-dir')
        save_json(config_file, config)
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('Requires transformers package for tokenizer') from exc
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=False, local_files_only=not args.allow_online)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    groups, preflight = make_eval_cohort(args, tok)
    print('Input preflight:\n' + json.dumps(preflight, indent=2), flush=True)
    if args.preflight_only:
        print('No Mistral or Ollama calls were made.')
        return
    if args.phase in ('all', 'predict'):
        predict_phase(args, groups)
    update_reports(args, groups)
    if args.phase in ('all', 'score'):
        score_phase(args, groups)
        update_reports(args, groups)
    print('\nComplete. Results in:', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
