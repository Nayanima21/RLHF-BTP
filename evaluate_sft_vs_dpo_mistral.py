#!/usr/bin/env python
"""Paired evaluation of Mistral Beauty SFT versus DPO-Iter1.

Designed for the user's Windows pi7 environment (torch 2.2.2+cu118,
transformers 4.43.3, peft 0.10.0, bitsandbytes 0.45.1) and Quadro P5000 16GB.

Both adapters share ONE 4-bit NF4 Mistral base. No fake bitsandbytes, no
silent prompt truncation. The EXACT DPO-generation strict instruction is
appended to both models. Same examples, same greedy decoding, same metrics.

Examples (run in C:\\Users\\Others\\Desktop\\reclaif):
    python evaluate_sft_vs_dpo_mistral.py --preflight-only --splits valid --max-examples 100
    python evaluate_sft_vs_dpo_mistral.py --splits valid --max-examples 5 --skip-diversity --out-dir beauty_eval_sft_dpo_smoke
    python evaluate_sft_vs_dpo_mistral.py --splits valid --max-examples 100 --skip-diversity --out-dir beauty_eval_sft_dpo_100
    python evaluate_sft_vs_dpo_mistral.py --splits valid --max-examples 0 --skip-diversity --out-dir beauty_eval_sft_dpo_full_valid

Interrupted runs automatically resume from per-example predictions IF the
configuration and prompt file have not changed. Use a new --out-dir for a
changed experimental setting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPTS = ROOT / 'git_folder' / 'RLHF-BTP' / 'beauty_prompt_examples2.jsonl'
SFT_ADAPTER = ROOT / 'mistral_beauty_sft_out4' / 'checkpoint-50'
DPO_ADAPTER = ROOT / 'train_beauty_dpo_full' / 'final_train_adapter'
BASE_MODEL = 'mistralai/Mistral-7B-Instruct-v0.3'

# Verbatim from the DPO preference generation/training scripts (including newlines).
STRICT_EXTRA = """

Important:
- Return compact JSON only.
- Copy product_id values exactly from the candidate list.
- Do not shorten, modify, invent, or complete product_id values.
- Every candidate product_id must appear exactly once.
- The output is invalid if even one product_id character is wrong.
"""
ASIN_RE = re.compile(r'\bB[0-9A-Z]{9}\b')
CANDIDATE_BLOCK_RE = re.compile(
    r'\[Candidate Item \d+\]\s*(.*?)(?=\n\[Candidate Item \d+\]|\n\nTask:|\Z)',
    re.DOTALL,
)


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--sft-adapter', type=Path, default=SFT_ADAPTER)
    p.add_argument('--dpo-adapter', type=Path, default=DPO_ADAPTER)
    p.add_argument('--prompt-file', type=Path, default=DEFAULT_PROMPTS)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'beauty_eval_sft_vs_dpo')
    p.add_argument('--models', nargs='+', choices=['sft', 'dpo'], default=['sft', 'dpo'])
    p.add_argument('--splits', nargs='+', choices=['valid', 'test'], default=['valid'])
    p.add_argument('--max-examples', type=int, default=100, help='0 = all rows in each chosen split, otherwise first N before length screening')
    p.add_argument('--max-input-tokens', type=int, default=7000, help='Skip (do not truncate) an input over this budget, for BOTH adapters')
    p.add_argument('--max-new-tokens', type=int, default=512, help='Generation token budget; 512 matches preference generation; raise if JSON is cut off')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--skip-diversity', action='store_true', help='Do not use sentence-transformers, fastest setup')
    p.add_argument('--embedding-model', default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--judge-explainability', action='store_true', help='Optional Ollama Gemma judge; can be very expensive')
    p.add_argument('--judge-model', default='gemma4:31b')
    p.add_argument('--ollama-url', default='http://localhost:11434/api/generate')
    p.add_argument('--judge-timeout', type=int, default=600)
    p.add_argument('--no-strict-extra', action='store_true', help='NOT recommended: differs from DPO generation')
    p.add_argument('--preflight-only', action='store_true', help='Validate inputs/lengths without loading Mistral weights')
    p.add_argument('--allow-online', action='store_true', help='Allow downloads if local model/tokenizer not cached')
    return p.parse_args()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open('r', encoding='utf-8-sig') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise ValueError(f'Invalid JSONL line {lineno} in {path}: {e}') from e
            if not isinstance(obj, dict):
                raise ValueError(f'Expected object on line {lineno} in {path}')
            rows.append(obj)
    return rows


def get_prompt(row: dict[str, Any]) -> str:
    for key in ('cleaned_prompt', 'original_prompt', 'prompt', 'input'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError('Missing prompt')


def get_candidates(row: dict[str, Any]) -> list[str]:
    for key in ('candidate_product_ids', 'candidate_ids', 'candidates', 'candidate_asins'):
        value = row.get(key)
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
    return []


def get_gold(row: dict[str, Any]) -> str | None:
    for key in (
        'target_product_id', 'ground_truth_product_id', 'gold_product_id',
        'label_product_id', 'answer_product_id', 'next_item_id', 'next_product_id',
        'positive_product_id', 'target', 'label', 'answer', 'gold',
    ):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, dict):
            for sk in ('product_id', 'item_id', 'asin', 'target_product_id'):
                nested = v.get(sk)
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return None


def make_full_prompt(prompt: str, extra_enabled: bool) -> str:
    if not extra_enabled or STRICT_EXTRA.strip() in prompt:
        return prompt
    return prompt + STRICT_EXTRA


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Lenient recovery is for diagnostics/ranking only, NOT strict validity."""
    t = raw.strip()
    try:
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    cleaned = re.sub(r'^```(?:json)?\s*', '', t)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    a, b = cleaned.find('{'), cleaned.rfind('}')
    if a >= 0 and b > a:
        try:
            v = json.loads(cleaned[a:b + 1])
            return v if isinstance(v, dict) else None
        except ValueError:
            pass
    return None


def parse_prediction(raw: str, candidates: list[str]) -> dict[str, Any]:
    """No auto-filling, repair, or re-ranking of a model's invalid response."""
    try:
        strict_obj = json.loads(raw.strip())
        if not isinstance(strict_obj, dict):
            strict_obj = None
    except ValueError:
        strict_obj = None
    obj = strict_obj if strict_obj is not None else extract_json_object(raw)
    recs = obj.get('recommendations') if obj is not None else None
    intents = obj.get('query_intent') if obj is not None else None
    raw_ids: list[str] = []
    extracted_ids: list[str] = []
    ranks: list[int] = []
    reasons: list[str] = []
    all_items_objects = isinstance(recs, list) and all(isinstance(x, dict) for x in recs)
    schema_product_ids = all_items_objects and all(
        isinstance(x.get('product_id'), str) and bool(x['product_id'].strip()) for x in recs
    )
    if isinstance(recs, list):
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            pid = next((rec[k].strip() for k in ('product_id', 'item_id', 'asin', 'id')
                        if isinstance(rec.get(k), str) and rec[k].strip()), None)
            if pid:
                raw_ids.append(pid)
                # For exploratory extracted metrics, retain valid IDs only;
                # STRICT metrics always assign zero to an invalid response.
                if pid in candidates and pid not in extracted_ids:
                    extracted_ids.append(pid)
            if type(rec.get('rank')) is int:
                ranks.append(rec['rank'])
            if isinstance(rec.get('reason'), str):
                reasons.append(rec['reason'].strip())
    parsed_from = 'json' if obj is not None else 'fallback'
    if obj is None:
        raw_ids = ASIN_RE.findall(raw)
        extracted_ids = []
        for pid in raw_ids:
            if pid in candidates and pid not in extracted_ids:
                extracted_ids.append(pid)
    n = len(candidates)
    checks = {
        'json_schema_valid': strict_obj is not None and isinstance(recs, list),
        'ids_valid': len(raw_ids) == n and len(set(raw_ids)) == n and set(raw_ids) == set(candidates) and bool(schema_product_ids),
        'ranks_valid': len(ranks) == n and ranks == list(range(1, n + 1)),
        'reasons_valid': len(reasons) == n and all(reasons),
        'intent_valid': isinstance(intents, list) and 1 <= len(intents) <= 3 and all(isinstance(x, str) and x.strip() for x in intents),
    }
    return {
        'strict_valid': all(checks.values()),
        'validation': checks,
        'parsed_from': parsed_from,
        'ranked_ids': extracted_ids,
        'raw_product_ids': raw_ids,
        'query_intent': intents if isinstance(intents, list) else [],
    }


def hit(ranking: list[str], gold: str, k: int) -> float:
    return float(gold in ranking[:k])


def ndcg(ranking: list[str], gold: str, k: int) -> float:
    if gold not in ranking[:k]:
        return 0.0
    return 1.0 / math.log2(ranking[:k].index(gold) + 2)


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def extract_candidate_texts(prompt: str) -> dict[str, str]:
    result = {}
    for block in CANDIDATE_BLOCK_RE.findall(prompt):
        m = re.search(r'^item_id:\s*(\S+)', block, re.MULTILINE)
        if not m:
            continue
        fields = []
        for key in ('title', 'store', 'brand', 'features', 'description'):
            mm = re.search(rf'^{key}:\s*(.*)$', block, re.MULTILINE)
            if mm and mm.group(1).strip() not in ('', '[missing]'):
                fields.append(mm.group(1).strip())
        pid = m.group(1)
        result[pid] = ' | '.join(fields) or pid
    return result


class DiversityScorer:
    def __init__(self, model_name: str, offline: bool) -> None:
        from sentence_transformers import SentenceTransformer
        # Critical: embedding model on CPU, leaving the 16 GB GPU for Mistral.
        self.model = SentenceTransformer(model_name, device='cpu', local_files_only=offline)
        self.cache: dict[str, Any] = {}

    def score(self, ranking: list[str], product_texts: dict[str, str]) -> float | None:
        ids = ranking[:3]
        if len(ids) < 2 or any(x not in product_texts for x in ids):
            return None
        missing = [pid for pid in ids if pid not in self.cache]
        if missing:
            emb = self.model.encode([product_texts[x] for x in missing], normalize_embeddings=True, convert_to_numpy=True)
            self.cache.update(zip(missing, emb))
        distances = [1.0 - float(self.cache[ids[i]] @ self.cache[ids[j]])
                     for i in range(len(ids)) for j in range(i + 1, len(ids))]
        return sum(distances) / len(distances)


def judge_explainability(prompt: str, response: str, args: argparse.Namespace) -> dict[str, Any]:
    judge_prompt = f'''You are evaluating the explainability of a recommendation response.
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
'''
    payload = json.dumps({
        'model': args.judge_model,
        'prompt': judge_prompt,
        'stream': False,
        'format': 'json',
        'options': {'temperature': 0.0},
        'keep_alive': '30m',
    }).encode('utf-8')
    req = urllib.request.Request(args.ollama_url, data=payload, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=args.judge_timeout) as f:
            outer = json.loads(f.read().decode('utf-8'))
        obj = extract_json_object(str(outer.get('response', ''))) or {}
        score = obj.get('score')
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not 1 <= float(score) <= 100:
            raise ValueError(f'Bad judge score: {score!r}')
        return {'score': float(score), 'reason': str(obj.get('reason', '')).strip(), 'error': None}
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        return {'score': None, 'reason': '', 'error': str(exc)}


def fingerprint(args: argparse.Namespace) -> dict[str, Any]:
    h = hashlib.sha256()
    with args.prompt_file.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {
        'schema_version': 1,
        'prompt_file_sha256': h.hexdigest(),
        'base_model': args.base_model,
        'sft_adapter': str(args.sft_adapter.resolve()),
        'dpo_adapter': str(args.dpo_adapter.resolve()),
        'models': args.models,
        'splits': args.splits,
        'max_examples': args.max_examples,
        'max_input_tokens': args.max_input_tokens,
        'max_new_tokens': args.max_new_tokens,
        'seed': args.seed,
        'strict_extra': not args.no_strict_extra,
        'skip_diversity': args.skip_diversity,
        'embedding_model': args.embedding_model,
        'judge_explainability': args.judge_explainability,
        'judge_model': args.judge_model,
        'ollama_url': args.ollama_url,
        'decoding': 'greedy_num_beams_1',
        'precision': '4bit_NF4_FP16_compute',
    }


def build_manifest(args: argparse.Namespace, tokenizer) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows = read_jsonl(args.prompt_file)
    groups = {}
    report = {}
    excluded = []
    manifest = []
    for split in args.splits:
        eligible_split = [r for r in rows if str(r.get('split', '')).lower() == split]
        if not eligible_split:
            raise ValueError(f'No examples found for {split} split')
        chosen_rows = eligible_split[:args.max_examples] if args.max_examples else eligible_split
        kept = []
        seen = set()
        for idx, row in enumerate(chosen_rows):
            qid = row.get('query_id')
            if qid is None:
                raise ValueError(f'Missing query_id: {split} row index {idx}')
            qkey = str(qid)
            if qkey in seen:
                raise ValueError(f'Duplicate query_id in {split}: {qid}')
            seen.add(qkey)
            candidates, gold = get_candidates(row), get_gold(row)
            if len(candidates) != 10 or len(set(candidates)) != 10 or not gold or gold not in candidates:
                excluded.append({'split': split, 'query_id': qid, 'reason': 'invalid_candidates_or_gold'})
                continue
            base_prompt = get_prompt(row)
            full_prompt = make_full_prompt(base_prompt, not args.no_strict_extra)
            rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': full_prompt}],
                                                     tokenize=False, add_generation_prompt=True)
            token_ids = tokenizer(rendered, add_special_tokens=False, truncation=False)['input_ids']
            n_tok = len(token_ids)
            if n_tok > args.max_input_tokens:
                excluded.append({'split': split, 'query_id': qid, 'reason': 'over_max_input_tokens', 'input_tokens': n_tok})
                continue
            prompt_hash = hashlib.sha256(full_prompt.encode('utf-8')).hexdigest()
            item = {
                'query_id': qid,
                'split': split,
                'prompt': full_prompt,
                'base_prompt': base_prompt,
                'prompt_hash': prompt_hash,
                'candidates': candidates,
                'gold': gold,
                'input_ids': token_ids,
                'input_tokens': n_tok,
            }
            kept.append(item)
            manifest.append({k: item[k] for k in ('query_id', 'split', 'prompt_hash', 'input_tokens', 'gold')})
        groups[split] = kept
        report[split] = {'source_rows': len(eligible_split), 'requested_rows': len(chosen_rows),
                         'eligible_rows': len(kept), 'excluded_rows': len(chosen_rows) - len(kept),
                         'min_input_tokens': min((x['input_tokens'] for x in kept), default=None),
                         'max_input_tokens': max((x['input_tokens'] for x in kept), default=None)}
        if not kept:
            raise RuntimeError(f'No examples remain after screening {split} (limit {args.max_input_tokens})')
    with (args.out_dir / 'evaluation_manifest.jsonl').open('w', encoding='utf-8') as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (args.out_dir / 'excluded_examples.jsonl').open('w', encoding='utf-8') as f:
        for row in excluded:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    save_json(args.out_dir / 'input_preflight.json', report)
    return groups, report


def metrics_for_response(raw: str, candidates: list[str], gold: str,
                         diversity: DiversityScorer | None, prompt: str,
                         args: argparse.Namespace) -> dict[str, Any]:
    parsed = parse_prediction(raw, candidates)
    rank = parsed['ranked_ids']
    valid = parsed['strict_valid']
    m = {
        'strict_valid': valid,
        'hit@1': hit(rank, gold, 1),
        'hit@3': hit(rank, gold, 3),
        'ndcg@3': ndcg(rank, gold, 3),
        'strict_hit@1': hit(rank, gold, 1) if valid else 0.0,
        'strict_hit@3': hit(rank, gold, 3) if valid else 0.0,
        'strict_ndcg@3': ndcg(rank, gold, 3) if valid else 0.0,
        'diversity@3': diversity.score(rank, extract_candidate_texts(prompt)) if diversity else None,
        'explainability': None,
    }
    explanation = judge_explainability(prompt, raw, args) if args.judge_explainability else {'score': None, 'reason': '', 'error': None}
    m['explainability'] = explanation['score']
    return {**m, 'validation': parsed['validation'], 'parsed_from': parsed['parsed_from'],
            'predicted_ranking': rank, 'predicted_top1': rank[0] if rank else None,
            'query_intent': parsed['query_intent'],
            'explainability_reason': explanation['reason'], 'explainability_error': explanation['error']}


def summarize(model_name: str, split: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ('hit@1', 'hit@3', 'ndcg@3', 'strict_hit@1', 'strict_hit@3', 'strict_ndcg@3', 'diversity@3', 'explainability')
    valid = [r for r in records if r['strict_valid']]
    result = {
        'model': model_name,
        'split': split,
        'num_evaluated': len(records),
        'num_strict_valid': len(valid),
        'valid_ratio': len(valid) / len(records) if records else None,
        'num_failed_to_finish_json': sum(not r['eos_terminated'] for r in records),
    }
    for m in metrics:
        values = [float(r[m]) for r in records if r.get(m) is not None]
        result[m] = mean(values)
    for m in ('hit@1', 'hit@3', 'ndcg@3'):
        result[f'valid_only_{m}'] = mean([float(r[m]) for r in valid])
    return result


def write_summary(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    save_json(out_dir / 'summary_metrics.json', rows)
    with (out_dir / 'summary_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def bootstrap_paired_ci(diffs: list[float], seed: int, replicates: int = 2000) -> list[float] | None:
    if len(diffs) < 2:
        return None
    rng = random.Random(seed)
    n = len(diffs)
    samples = []
    for _ in range(replicates):
        samples.append(sum(diffs[rng.randrange(n)] for __ in range(n)) / n)
    samples.sort()
    return [samples[int(.025 * (replicates - 1))], samples[int(.975 * (replicates - 1))]]


def write_paired(out_dir: Path, split: str, seed: int, expected_n: int) -> None:
    sft_path, dpo_path = (out_dir / f'{m}_{split}_predictions.jsonl' for m in ('sft', 'dpo'))
    if not sft_path.exists() or not dpo_path.exists():
        return
    sft, dpo = read_jsonl(sft_path), read_jsonl(dpo_path)
    if len(sft) != expected_n or len(dpo) != expected_n:
        return  # no partially paired summary; interruption-safe
    smap = {str(r['query_id']): r for r in sft}
    dmap = {str(r['query_id']): r for r in dpo}
    if set(smap) != set(dmap) or len(smap) != expected_n:
        raise ValueError('SFT and DPO do not have identical evaluation query sets')
    keys = ('strict_valid', 'hit@1', 'hit@3', 'ndcg@3', 'strict_hit@1', 'strict_hit@3', 'strict_ndcg@3')
    compare = {'split': split, 'paired_examples': expected_n, 'metrics': {}}
    for key in keys:
        vals = []
        for qid in smap:
            a, b = float(smap[qid][key]), float(dmap[qid][key])
            vals.append(b - a)
        compare['metrics'][key] = {
            'sft_mean': mean([float(smap[q][key]) for q in smap]),
            'dpo_mean': mean([float(dmap[q][key]) for q in smap]),
            'dpo_minus_sft': mean(vals),
            'dpo_wins': sum(v > 1e-10 for v in vals),
            'sft_wins': sum(v < -1e-10 for v in vals),
            'ties': sum(abs(v) <= 1e-10 for v in vals),
            'paired_bootstrap_95pct_ci': bootstrap_paired_ci(vals, seed),
        }
    save_json(out_dir / f'paired_comparison_{split}.json', compare)
    print(f'\nPaired SFT vs DPO ({split}):')
    for k, v in compare['metrics'].items():
        print(f'  {k:20s} SFT={v["sft_mean"]:.4f} DPO={v["dpo_mean"]:.4f} delta={v["dpo_minus_sft"]:+.4f}')


def run() -> None:
    args = args_parser()
    if args.max_examples < 0 or args.max_input_tokens < 256 or args.max_new_tokens < 1:
        raise ValueError('Invalid token/example limit')
    args.prompt_file = args.prompt_file.resolve()
    args.out_dir = args.out_dir.resolve()
    args.sft_adapter = args.sft_adapter.resolve()
    args.dpo_adapter = args.dpo_adapter.resolve()
    if not args.prompt_file.is_file():
        raise FileNotFoundError(args.prompt_file)
    for name in args.models:
        ap = args.sft_adapter if name == 'sft' else args.dpo_adapter
        if not (ap / 'adapter_config.json').is_file():
            raise FileNotFoundError(f'{name.upper()} adapter missing adapter_config.json: {ap}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if not args.allow_online:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'

    # Lazy ML imports: parser/metrics unit tests can run without CUDA packages.
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
        from peft import PeftModel
        import bitsandbytes  # noqa: F401 -- never fake the quantization backend
    except Exception as exc:
        raise RuntimeError('Use pi7: torch, transformers, peft, bitsandbytes, accelerate needed. No fake bitsandbytes.') from exc
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=False, local_files_only=not args.allow_online)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'

    cfg = fingerprint(args)
    cfg_path = args.out_dir / 'run_config.json'
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding='utf-8'))
        if old != cfg:
            raise RuntimeError('The existing output folder belongs to a DIFFERENT evaluation configuration. Use a new --out-dir.')
    else:
        # A new run must not accidentally inherit prediction files with no config.
        if any(args.out_dir.glob('*_predictions.jsonl')):
            raise RuntimeError('Prediction files exist without run_config.json. Use another --out-dir.')
        save_json(cfg_path, cfg)
    groups, report = build_manifest(args, tok)
    print('Evaluation preflight:', json.dumps(report, indent=2), flush=True)
    if args.preflight_only:
        print('Preflight complete. No Mistral weights loaded.')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('The pi7 CUDA GPU is required for this 4-bit eval script')
    print(f'GPU: {torch.cuda.get_device_name(0)}; GPU memory {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB', flush=True)
    print('Loading one 4-bit Mistral base for BOTH adapters ...', flush=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=quant, torch_dtype=torch.float16,
        device_map={'': 0}, low_cpu_mem_usage=True, local_files_only=not args.allow_online,
    )
    if 'sft' in args.models:
        model = PeftModel.from_pretrained(model, str(args.sft_adapter), adapter_name='sft_eval', is_trainable=False)
        if 'dpo' in args.models:
            model.load_adapter(str(args.dpo_adapter), adapter_name='dpo_eval', is_trainable=False)
    else:
        model = PeftModel.from_pretrained(model, str(args.dpo_adapter), adapter_name='dpo_eval', is_trainable=False)
    model.eval()
    diversity = None
    if not args.skip_diversity:
        print('Loading optional diversity embedding model on CPU ...', flush=True)
        diversity = DiversityScorer(args.embedding_model, offline=not args.allow_online)
    if args.judge_explainability:
        print('Gemma explainability judging enabled; ensure Ollama has resources separately.', flush=True)

    summaries = []
    for name in args.models:
        model.set_adapter('sft_eval' if name == 'sft' else 'dpo_eval')
        model.eval()
        print(f'\nEvaluating {name.upper()} adapter ...', flush=True)
        for split, items in groups.items():
            out = args.out_dir / f'{name}_{split}_predictions.jsonl'
            existing = read_jsonl(out) if out.exists() else []
            old_by_id = {str(x['query_id']): x for x in existing}
            if len(existing) != len(old_by_id):
                raise RuntimeError(f'Duplicate query ID in resume file {out}')
            allowed = {str(x['query_id']): x for x in items}
            for qid, prior in old_by_id.items():
                item = allowed.get(qid)
                if item is None or item['prompt_hash'] != prior.get('prompt_hash') or prior.get('gold_product_id') != item['gold']:
                    raise RuntimeError(f'Resume mismatch for query {qid} in {out}')
            print(f'{name}/{split}: {len(items)} eligible; {len(existing)} already completed', flush=True)
            with out.open('a', encoding='utf-8') as f:
                for i, item in enumerate(items, 1):
                    qid = str(item['query_id'])
                    if qid in old_by_id:
                        continue
                    ids = torch.tensor([item['input_ids']], device='cuda:0', dtype=torch.long)
                    mask = torch.ones_like(ids)
                    try:
                        with torch.inference_mode():
                            generated = model.generate(
                                input_ids=ids, attention_mask=mask,
                                do_sample=False, num_beams=1,
                                max_new_tokens=args.max_new_tokens,
                                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                use_cache=True,
                            )
                    except torch.cuda.OutOfMemoryError as exc:
                        raise RuntimeError(
                            f'CUDA OOM at {name}/{split}, query_id={qid}, input_tokens={item["input_tokens"]}. '
                            'Completed predictions are saved. Reduce --max-input-tokens and use a NEW --out-dir.'
                        ) from exc
                    new_ids = generated[0, ids.shape[1]:].tolist()
                    response = tok.decode(new_ids, skip_special_tokens=True).strip()
                    eos_terminated = bool(new_ids and new_ids[-1] == tok.eos_token_id)
                    m = metrics_for_response(response, item['candidates'], item['gold'],
                                             diversity, item['prompt'], args)
                    record = {
                        'query_id': item['query_id'], 'split': split, 'model': name,
                        'prompt_hash': item['prompt_hash'], 'gold_product_id': item['gold'],
                        'candidate_product_ids': item['candidates'],
                        'input_tokens': item['input_tokens'], 'generated_tokens': len(new_ids),
                        'eos_terminated': eos_terminated,
                        **m, 'raw_response': response,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    f.flush()
                    old_by_id[qid] = record
                    if i % 10 == 0 or i == len(items):
                        print(f'[{name}/{split}] {i}/{len(items)}; strict_valid={m["strict_valid"]}; response_tokens={len(new_ids)}', flush=True)
            ordered = [old_by_id[str(item['query_id'])] for item in items]
            summaries.append(summarize(name, split, ordered))
            write_summary(args.out_dir, summaries)
            write_paired(args.out_dir, split, args.seed, len(items))
    for split, items in groups.items():
        write_paired(args.out_dir, split, args.seed, len(items))
    print('\nFINAL SUMMARY')
    print(json.dumps(summaries, indent=2), flush=True)
    print('\nResults:', args.out_dir, flush=True)


if __name__ == '__main__':
    run()
