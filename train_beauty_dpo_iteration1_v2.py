#!/usr/bin/env python
"""Beauty recommender DPO Iteration 1 (re-run), TRL 0.11.1 / Windows pi7.

Default: ranking-focused, ONE pair per query_id. Optionally add a capped
fraction of AI-judged tie pairs. Independently verify every preference against
original TRAIN labels (never use validation/test labels in pair construction).

Training initializes BOTH policy and frozen reference LoRA from the ORIGINAL
SFT adapter checkpoint-50, sharing one quantized 4-bit Mistral base. It never
loads the old DPO checkpoint.

Commands:
  python train_beauty_dpo_iteration1_v2.py --self-test
  python train_beauty_dpo_iteration1_v2.py --audit-only
  python train_beauty_dpo_iteration1_v2.py --preflight-only
  python train_beauty_dpo_iteration1_v2.py --max-examples 12 --max-steps 8 --grad-accum 1 --out-dir dpo1_v2_smoke
  python train_beauty_dpo_iteration1_v2.py --out-dir dpo1_v2_rank_full
  python train_beauty_dpo_iteration1_v2.py --ai-max-fraction .20 --out-dir dpo1_v2_mixed_full

Place alongside generate_beauty_dpo_pairs_v4.py. This is a new experiment; it
will not overwrite the original SFT adapter, DPO adapter or preference files.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
from typing import Any

import generate_beauty_dpo_pairs_v4 as gen

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'git_folder' / 'RLHF-BTP'
DEFAULT_PROMPTS = DATA_DIR / 'beauty_prompt_examples2.jsonl'
DEFAULT_RANK = DATA_DIR / 'beauty_dpo_pairs_v4_full' / 'beauty_dpo_pairs_rank_one.jsonl'
DEFAULT_AI = DATA_DIR / 'beauty_dpo_pairs_v4_full' / 'beauty_dpo_pairs_ai.jsonl'
SFT_ADAPTER = ROOT / 'mistral_beauty_sft_out4' / 'checkpoint-50'
POLICY_ADAPTER = 'policy'
REF_ADAPTER = 'reference'
STRICT_EXTRA = gen.STRICT_EXTRA
VERSION = 'beauty_dpo1_retrain_v2_1'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--rank-pairs', type=Path, default=DEFAULT_RANK,
                   help='Ranking pair file; use rank_one, NOT rank_all, for default fair weighting')
    p.add_argument('--ai-pairs', type=Path, default=DEFAULT_AI)
    p.add_argument('--ai-max-fraction', type=float, default=0.0,
                   help='Maximum AI tie pairs as fraction of final training pairs; 0 means ranking-only')
    p.add_argument('--prompt-file', type=Path, default=DEFAULT_PROMPTS)
    p.add_argument('--base-model', default=gen.BASE_MODEL)
    p.add_argument('--sft-adapter', type=Path, default=SFT_ADAPTER)
    p.add_argument('--out-dir', type=Path, default=ROOT / 'train_beauty_dpo_iteration1_v2')
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--max-examples', type=int, default=0,
                   help='0=all eligible; otherwise choose seeded-shuffled subset AFTER length screening')
    p.add_argument('--max-seq-tokens', type=int, default=7000)
    p.add_argument('--min-kept-fraction', type=float, default=0.65)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--max-steps', type=int, default=-1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-6)
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--warmup-steps', type=int, default=5)
    p.add_argument('--logging-steps', type=int, default=1)
    p.add_argument('--max-clip-warning', type=float, default=10000.0,
                   help='Warn if the PRE-clip gradient norm is large (not proof of instability)')
    p.add_argument('--allow-online', action='store_true')
    return p.parse_args()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def load_ground_truth(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing prompt dataset: {path}')
    ground = {}
    for row in gen.read_jsonl(path):
        if str(row.get('split', '')).lower() != 'train':
            continue
        qid = str(row.get('query_id', ''))
        if not qid or qid in ground:
            raise ValueError(f'Missing/duplicate training query_id={qid}')
        ground[qid] = row
    if not ground:
        raise ValueError('No train examples in prompt file')
    return ground


def audit_file(path: Path, kind: str, ground: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Fail closed on invalid records rather than silently training on bad labels."""
    if not path.is_file():
        raise FileNotFoundError(f'Missing {kind} preference file: {path}')
    accepted, errors, seen = [], [], set()
    with path.open('r', encoding='utf-8-sig') as fh:
        for line_no, text in enumerate(fh, 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                if not isinstance(row, dict) or row.get('split') != 'train':
                    raise ValueError('Not a train pair object')
                qid = str(row.get('query_id', ''))
                if not qid or qid not in ground:
                    raise ValueError('Unknown query_id or not in train split')
                if qid in seen:
                    raise ValueError('Repeated query_id; use rank_one, not rank_all')
                prompt, chosen, rejected = (row.get(k) for k in ('prompt', 'chosen', 'rejected'))
                if not all(isinstance(x, str) and x.strip() for x in (prompt, chosen, rejected)):
                    raise ValueError('Missing prompt/chosen/rejected')
                if chosen.strip() == rejected.strip():
                    raise ValueError('Identical chosen and rejected responses')
                source = ground[qid]
                if prompt != gen.get_prompt(source):
                    raise ValueError('Prompt text differs from original training dataset')
                ids = gen.get_candidates(source)
                if len(ids) != 10 or len(set(ids)) != 10 or not gen.candidates_appear_in_prompt(prompt, ids):
                    raise ValueError('Invalid candidate list or candidate details absent')
                gold = gen.get_gold(source)
                if not gold or gold not in ids:
                    raise ValueError('Training target missing/not among candidates')
                a = gen.strict_parse_response(chosen, ids)
                b = gen.strict_parse_response(rejected, ids)
                if not a['strict_valid'] or not b['strict_valid']:
                    raise ValueError('Both chosen AND rejected must be strict-valid')
                ga, gb = gen.ndcg3(a['ranked_ids'], gold), gen.ndcg3(b['ranked_ids'], gold)
                delta = ga - gb
                if kind == 'ranking' and delta <= 1e-12:
                    raise ValueError(f'Not a strict positive NDCG ranking preference: {delta:.6f}')
                if kind == 'ai' and abs(delta) > 1e-12:
                    raise ValueError(f'AI tie pair has unequal NDCG: {delta:.6f}')
                pair_id = str(row.get('pair_id') or f'{qid}:{kind}')
                accepted.append({'query_id': source['query_id'], 'prompt': prompt,
                                 'chosen': chosen, 'rejected': rejected,
                                 'pair_id': pair_id, 'kind': kind,
                                 'ndcg_advantage': delta})
                seen.add(qid)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                errors.append({'file': str(path), 'line': line_no, 'error': str(exc)})
    return accepted, errors


def build_dataset(rank: list[dict], ai: list[dict], ai_max_fraction: float, seed: int) -> tuple[list[dict], dict]:
    if not 0 <= ai_max_fraction < 1:
        raise ValueError('--ai-max-fraction must be in [0,1)')
    result = list(rank)
    rank_ids = {str(r['query_id']) for r in rank}
    free_ai = [a for a in ai if str(a['query_id']) not in rank_ids]
    random.Random(seed).shuffle(free_ai)
    cap = math.floor(len(rank) * ai_max_fraction / (1 - ai_max_fraction))
    selected_ai = free_ai[:cap]
    result.extend(selected_ai)
    random.Random(seed).shuffle(result)
    if len({str(r['query_id']) for r in result}) != len(result):
        raise RuntimeError('Multiple preference pairs for one prompt; refuse uncontrolled reweighting')
    return result, {'ranking_pairs': len(rank), 'ai_pairs_available_without_rank_overlap': len(free_ai),
                    'ai_pairs_selected': len(selected_ai), 'final_pairs': len(result),
                    'actual_ai_fraction': len(selected_ai) / len(result) if result else 0.0}


def render_prompt(tokenizer, raw_prompt):
    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': raw_prompt + STRICT_EXTRA}],
        tokenize=False, add_generation_prompt=True)
    bos = tokenizer.bos_token
    if not bos or not rendered.startswith(bos):
        raise RuntimeError('Expected leading Mistral BOS; review tokenizer/chat template')
    return rendered[len(bos):]


def audited_lengths(tokenizer, prompt_without_bos, chosen, rejected):
    prompt_ids = tokenizer(prompt_without_bos, add_special_tokens=False)['input_ids']
    counts = []
    for answer in (chosen, rejected):
        joined = tokenizer(prompt_without_bos + answer, add_special_tokens=False)['input_ids']
        separate = tokenizer(answer, add_special_tokens=False)['input_ids']
        counts.append(max(len(joined), len(prompt_ids) + len(separate)) + 10)
    return counts


def verify_trl_tokenization(tokenizer, dataset, source, max_tokens):
    if len(dataset) != len(source):
        raise RuntimeError('TRL unexpectedly changed dataset size')
    checked = 0
    for i, row in enumerate(source):
        encoded = dataset[i]
        for side in ('chosen', 'rejected'):
            ids = list(encoded[f'{side}_input_ids'])
            labels = list(encoded[f'{side}_labels'])
            if len(ids) > max_tokens or not ids or tokenizer.bos_token_id != ids[0]:
                raise RuntimeError(f'{row["query_id"]}: invalid sequence length or BOS ({side})')
            if len(ids) > 1 and tokenizer.bos_token_id == ids[1]:
                raise RuntimeError(f'{row["query_id"]}: double BOS ({side})')
            response_tokens = [tid for tid, label in zip(ids, labels) if label != -100]
            if len(response_tokens) < 4 or response_tokens[-1] != tokenizer.eos_token_id:
                raise RuntimeError(f'{row["query_id"]}: truncated or empty completion ({side})')
            expected_tail = tokenizer(row[side], add_special_tokens=False)['input_ids']
            n = min(10, len(expected_tail), len(response_tokens)-1)
            if n and response_tokens[-n-1:-1] != expected_tail[-n:]:
                raise RuntimeError(f'{row["query_id"]}: completion tail changed in TRL ({side})')
            checked += 1
    print(f'Checked {checked} TRL completion encodings; no double BOS/cut EOS/truncated tails.', flush=True)


def adapter_distance(model, torch):
    """Compare the trainable policy LoRA with the frozen SFT reference LoRA."""
    params = dict(model.named_parameters())
    matches = 0
    sum_sq, max_abs = 0.0, 0.0
    for name, p in params.items():
        if f'.{POLICY_ADAPTER}.' not in name:
            continue
        other_name = name.replace(f'.{POLICY_ADAPTER}.', f'.{REF_ADAPTER}.')
        ref = params.get(other_name)
        if ref is None:
            raise RuntimeError(f'Missing corresponding frozen reference weight: {other_name}')
        with torch.no_grad():
            diff = p.detach().float() - ref.detach().float()
            sum_sq += float(torch.sum(diff.square()).item())
            max_abs = max(max_abs, float(diff.abs().max().item()))
        matches += 1
    if matches == 0:
        raise RuntimeError('Could not find any policy LoRA parameters')
    return {'matched_lora_tensors': matches, 'l2_distance': math.sqrt(sum_sq),
            'max_abs_difference': max_abs}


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
        from transformers import TrainerCallback
    except Exception as exc:
        raise RuntimeError('Missing pi7 DPO dependencies') from exc
    if Version(trl.__version__) != Version('0.11.1'):
        raise RuntimeError(f'Expected TRL 0.11.1, got {trl.__version__}; verify API before changing versions')
    print(f'Loaded torch={torch.__version__}, transformers={transformers.__version__}, trl={trl.__version__}, '
          f'peft={peft.__version__}, bitsandbytes={bitsandbytes.__version__}', flush=True)
    return torch, Dataset, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed, PeftModel, prepare_model_for_kbit_training, DPOConfig, DPOTrainer, TrainerCallback


def self_test():
    # Pure local unit tests, no model download.
    ids = [f'B{i:09d}' for i in range(10)]
    def answer(order):
        return json.dumps({'query_intent': ['beauty'], 'recommendations':
                           [{'rank': i+1, 'product_id': item, 'reason': 'reason'}
                            for i, item in enumerate(order)]})
    gold = ids[0]
    prompt = ('You are a recommendation engine for beauty and personal care products.\n\n'
              'User interaction history (oldest to newest):\n'
              '[History Item 1]\nitem_id: B123456789\ntitle: one\n\n'
              'Candidate items:\n' + ''.join(f'\n[Candidate Item {i+1}]\nitem_id: {x}\ntitle: item\n'
                                            for i, x in enumerate(ids)) + '\nTask:\nRank items')
    source = {'query_id': 0, 'split': 'train', 'cleaned_prompt': prompt,
              'candidate_product_ids': ids, 'target_product_id': gold}
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pp = Path(td) / 'train.jsonl'
        rr = Path(td) / 'rank.jsonl'
        aa = Path(td) / 'ai.jsonl'
        save_jsonl(pp, [source])
        save_jsonl(rr, [{'query_id': 0, 'split': 'train', 'prompt': prompt,
                        'chosen': answer(ids), 'rejected': answer(ids[1:]+ids[:1])}])
        save_jsonl(aa, [{'query_id': 0, 'split': 'train', 'prompt': prompt,
                        'chosen': answer(ids), 'rejected': answer(ids)}])
        ground = load_ground_truth(pp)
        ranks, errors = audit_file(rr, 'ranking', ground)
        assert len(ranks) == 1 and not errors, errors
        ai, errors = audit_file(aa, 'ai', ground)
        assert not ai and len(errors) == 1  # identical AI responses invalid
        out, stats = build_dataset(ranks, [], .2, 42)
        assert len(out) == 1 and stats['ai_pairs_selected'] == 0
    print('SELF-TEST PASSED: split integrity, strict JSON, metric superiority, duplicate-group control, AI cap.')


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.max_examples < 0 or args.max_seq_tokens < 512 or args.batch_size < 1 or args.grad_accum < 1:
        raise ValueError('Invalid example/token/batch settings')
    if args.epochs <= 0 or args.beta <= 0 or args.lr <= 0 or args.max_grad_norm <= 0:
        raise ValueError('Invalid optimizer settings')
    if args.max_steps == 0 or args.warmup_steps < 0 or not 0 <= args.min_kept_fraction <= 1:
        raise ValueError('Invalid step/warmup/retention settings')
    if not args.allow_online:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = out_dir / 'final_train_adapter'
    ground = load_ground_truth(args.prompt_file)
    rank, rank_errors = audit_file(args.rank_pairs, 'ranking', ground)
    ai, ai_errors = (audit_file(args.ai_pairs, 'ai', ground) if args.ai_max_fraction > 0 else ([], []))
    save_json(out_dir / 'pair_audit.json', {
        'algorithm_version': VERSION,
        'rank_pairs_file': str(args.rank_pairs), 'ai_pairs_file': str(args.ai_pairs) if args.ai_max_fraction > 0 else None,
        'ranking_pairs_accepted': len(rank), 'ranking_errors': rank_errors[:100],
        'ai_pairs_accepted': len(ai), 'ai_errors': ai_errors[:100],
        'num_train_prompts': len(ground),
    })
    if rank_errors or ai_errors:
        raise RuntimeError(f'Input pairs failed strict audit (rank errors={len(rank_errors)}, ai errors={len(ai_errors)}); see pair_audit.json')
    selected, selection_report = build_dataset(rank, ai, args.ai_max_fraction, args.seed)
    save_json(out_dir / 'dataset_selection.json', selection_report)
    if not selected:
        raise RuntimeError('No training pairs selected')
    print('Validated:', json.dumps(selection_report, indent=2), flush=True)
    if args.audit_only:
        print('Audit only: no tokenizer or GPU loaded.')
        return
    (torch, Dataset, AutoTokenizer, AutoModelForCausalLM,
     BitsAndBytesConfig, set_seed, PeftModel, prepare_model_for_kbit_training,
     DPOConfig, DPOTrainer, TrainerCallback) = load_software()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=False,
                                              local_files_only=not args.allow_online)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    prepared, too_long = [], []
    lengths = []
    for row in selected:
        prompt = render_prompt(tokenizer, row['prompt'])
        limits = audited_lengths(tokenizer, prompt, row['chosen'], row['rejected'])
        n = max(limits)
        lengths.append(n)
        if n > args.max_seq_tokens:
            too_long.append({'query_id': row['query_id'], 'pair_id': row['pair_id'],
                             'chosen_tokens': limits[0], 'rejected_tokens': limits[1]})
        else:
            prepared.append({**row, 'prompt': prompt, '_length': n})
    save_jsonl(out_dir / 'too_long_skipped.jsonl', too_long)
    lengths.sort()
    def pct(q):
        return lengths[min(len(lengths)-1, round(q * (len(lengths)-1)))]
    report = {'candidate_pairs': len(selected), 'max_seq_tokens': args.max_seq_tokens,
              'kept_under_budget': len(prepared), 'skipped_too_long': len(too_long),
              'kept_fraction': len(prepared)/len(selected),
              'estimated_token_quantiles': {'min': lengths[0], 'p50': pct(.5),
                                            'p90': pct(.9), 'max': lengths[-1]},
              'training_prompt_includes_strict_extra': True}
    save_json(out_dir / 'token_length_audit.json', report)
    print('Token audit:', json.dumps(report, indent=2), flush=True)
    if args.preflight_only:
        print('Preflight only: no base model loaded.')
        return
    if report['kept_fraction'] < args.min_kept_fraction:
        raise RuntimeError('Too many long examples filtered; shorten context or set a justifiable retention threshold')
    if not prepared:
        raise RuntimeError('No eligible pairs to train')
    if adapter_out.exists():
        raise FileExistsError(f'Refusing to overwrite existing DPO adapter: {adapter_out}')
    if args.max_examples:
        prepared = prepared[:args.max_examples]
    ds = Dataset.from_list([{'prompt': r['prompt'], 'chosen': r['chosen'],
                             'rejected': r['rejected']} for r in prepared])
    save_jsonl(out_dir / 'actual_training_pairs.jsonl',
               [{'query_id': r['query_id'], 'pair_id': r['pair_id'], 'kind': r['kind'],
                 'ndcg_advantage': r['ndcg_advantage'], 'prompt': r['prompt'],
                 'chosen': r['chosen'], 'rejected': r['rejected']}
                for r in prepared])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required for this model')
    if not (args.sft_adapter / 'adapter_config.json').is_file():
        raise FileNotFoundError(f'Missing SFT adapter: {args.sft_adapter}')
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant,
                                               torch_dtype=torch.float16,
                                               device_map={'':0}, low_cpu_mem_usage=True,
                                               local_files_only=not args.allow_online)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                          gradient_checkpointing_kwargs={'use_reentrant': False})
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True,
                                    adapter_name=POLICY_ADAPTER)
    model.load_adapter(str(args.sft_adapter), adapter_name=REF_ADAPTER, is_trainable=False)
    model.set_adapter(POLICY_ADAPTER)
    for name, param in model.named_parameters():
        if f'.{REF_ADAPTER}.' in name:
            param.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable <= 0:
        raise RuntimeError('Policy LoRA is not trainable')
    if any(p.requires_grad for n,p in model.named_parameters() if f'.{REF_ADAPTER}.' in n):
        raise RuntimeError('Frozen reference has trainable parameters')
    before = adapter_distance(model, torch)
    save_json(out_dir / 'adapter_difference_before.json', before)
    if before['max_abs_difference'] > 1e-6:
        raise RuntimeError('Policy and frozen reference differ BEFORE training; check SFT checkpoint')
    print(f'Policy trainable parameters: {trainable:,}; reference difference before training: {before}', flush=True)
    config = DPOConfig(
        output_dir=str(out_dir / 'trainer_state'),
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, beta=args.beta,
        max_length=args.max_seq_tokens, max_prompt_length=args.max_seq_tokens,
        truncation_mode='keep_start',
        model_adapter_name=POLICY_ADAPTER, ref_adapter_name=REF_ADAPTER,
        gradient_checkpointing=False,
        # AMP fp16 caused NaN/overflow in an earlier pilot. Keep compute dtype FP16
        # inside NF4, but disable fp16 dynamic loss scaling at trainer level.
        fp16=False, bf16=False,
        max_grad_norm=args.max_grad_norm,
        optim='adamw_torch', lr_scheduler_type='constant_with_warmup',
        warmup_steps=args.warmup_steps,
        logging_strategy='steps', logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy='no', report_to='none', dataloader_num_workers=0,
        remove_unused_columns=False, seed=args.seed,
    )
    trainer = DPOTrainer(model=model, ref_model=None, args=config,
                         train_dataset=ds, tokenizer=tokenizer)
    verify_trl_tokenization(tokenizer, trainer.train_dataset, prepared, args.max_seq_tokens)
    class Monitor(TrainerCallback):
        def on_log(self, args_unused, state, control, logs=None, **kwargs):
            if not logs:
                return
            for key in ('loss', 'grad_norm', 'rewards/margins'):
                value = logs.get(key)
                if value is not None and not math.isfinite(float(value)):
                    print(f'[HALT] Nonfinite {key} at step {state.global_step}: {value}', flush=True)
                    control.should_training_stop = True
            norm = logs.get('grad_norm')
            if norm is not None and float(norm) > args.max_clip_warning:
                print(f'[WARN] Very large PRE-clipping grad_norm={norm:.2g} at step {state.global_step}; '
                      'review updates/reward margins (this is not proof of overflow).', flush=True)
            return control
    trainer.add_callback(Monitor())
    print('Starting DPO. This is a fresh policy initialized from SFT, not the previous DPO adapter.', flush=True)
    result = trainer.train()
    save_json(out_dir / 'train_log_history.json', trainer.state.log_history)
    save_json(out_dir / 'train_metrics.json', result.metrics)
    after = adapter_distance(model, torch)
    save_json(out_dir / 'adapter_difference_after.json', after)
    if not math.isfinite(after['l2_distance']) or after['max_abs_difference'] <= 0:
        raise RuntimeError('The policy did not change; check optimizer and model adapter before evaluating')
    model.set_adapter(POLICY_ADAPTER)
    model.save_pretrained(str(adapter_out), selected_adapters=[POLICY_ADAPTER], safe_serialization=True)
    named = adapter_out / POLICY_ADAPTER
    if named.is_dir() and (named / 'adapter_config.json').is_file():
        for source in named.iterdir():
            target = adapter_out / source.name
            if target.exists():
                raise FileExistsError(f'Adapter export conflict: {target}')
            shutil.move(str(source), str(target))
        named.rmdir()
    if not (adapter_out / 'adapter_config.json').is_file():
        raise RuntimeError('Adapter not saved at expected path; check PEFT output')
    tokenizer.save_pretrained(str(adapter_out))
    logs = [r for r in trainer.state.log_history if 'loss' in r]
    mean_margin = [r.get('rewards/margins') for r in logs if r.get('rewards/margins') is not None]
    training_diagnostics = {
        'version': VERSION, 'num_train_examples': len(prepared),
        'rank_pairs': sum(r['kind']=='ranking' for r in prepared),
        'ai_pairs': sum(r['kind']=='ai' for r in prepared),
        'trainable_lora_parameters': trainable,
        'before_reference_distance': before,
        'after_reference_distance': after,
        'loss_first': logs[0].get('loss') if logs else None,
        'loss_last': logs[-1].get('loss') if logs else None,
        'reward_margin_first': mean_margin[0] if mean_margin else None,
        'reward_margin_last': mean_margin[-1] if mean_margin else None,
        'note': 'A changed LoRA alone does not prove improved ranking. Evaluate against SFT on the SAME held-out validation rows.'
    }
    save_json(out_dir / 'learning_diagnostics.json', training_diagnostics)
    print('Saved:', adapter_out, '\n', json.dumps(training_diagnostics, indent=2), flush=True)


if __name__ == '__main__':
    main()
