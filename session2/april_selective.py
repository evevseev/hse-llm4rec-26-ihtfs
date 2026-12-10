#!/usr/bin/env python3
# Generated with an AI assistant.
"""April holdout: call JSON-constrained Qwen for 20 long-history users only."""
from __future__ import annotations

import argparse
import json
import hashlib
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SESSION2 = Path(__file__).resolve().parent
SESSION3 = ROOT / 'session3'
sys.path.insert(0, str(SESSION2))
sys.path.insert(0, str(SESSION3))

import experiment
from json_constraint import JSON_SCHEMA, make_prefix_allowed_tokens_fn


DEFAULT_DATA = ROOT / 'data' / 'FAR-Trans'
DEFAULT_OUTPUT = SESSION2 / 'outputs' / 'april_selective'
BLOCK_SIZE = 5
USER_COUNT = 100
QWEN_USER_COUNT = 20


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def load_frozen(output_dir: Path) -> tuple[dict, list[dict]]:
    protocol = read_json(output_dir / 'protocol.json')
    if protocol.get('split') != 'april_selective':
        raise ValueError('Expected frozen April selective protocol')
    rows = experiment.read_jsonl(output_dir / 'frozen_inputs.jsonl')
    if len(rows) != USER_COUNT or [row['user_id'] for row in rows] != protocol['users']:
        raise ValueError('Frozen inputs must contain the ordered 100-user April cohort')
    if any(row.get('protocol_hash') != protocol['protocol_hash'] for row in rows):
        raise ValueError('Frozen inputs contain a different protocol hash')
    policy = protocol.get('selection_policy', {})
    if policy.get('selected_user_count') != QWEN_USER_COUNT:
        raise ValueError('April gate must select exactly 20 users')
    selected = [row['user_id'] for row in rows if row.get('selected_for_qwen') is True]
    if len(selected) != QWEN_USER_COUNT or len(set(selected)) != QWEN_USER_COUNT:
        raise ValueError('Frozen gate selection does not match its protocol')
    ordered_by_history = sorted(
        enumerate(rows),
        key=lambda pair: (-pair[1]['history_distinct_buy_assets'], pair[0]))
    expected = [row['user_id'] for _, row in ordered_by_history[:QWEN_USER_COUNT]]
    if policy.get('selected_users') != expected or set(selected) != set(expected):
        raise ValueError('Gate selection is not the top 20 by frozen pre-cutoff history length')
    for row in rows:
        actual_hash = hashlib.sha256(row['prompt'].encode('utf-8')).hexdigest()
        if actual_hash != row['prompt_sha256']:
            raise ValueError(f"{row['user_id']}: frozen prompt/hash mismatch")
    return protocol, rows


def prepare(data_dir: Path, output_dir: Path) -> dict:
    if (output_dir / 'responses.jsonl').exists():
        raise ValueError('Refusing to re-prepare an output directory with saved responses')
    manifest = experiment.build_run(output_dir, data_dir, 'april_selective', USER_COUNT)
    protocol, rows = load_frozen(output_dir)
    result = {
        'status': 'prepared',
        'split': protocol['split'],
        'cutoff': protocol['cutoff'],
        'label_window': protocol['label_window'],
        'users': len(rows),
        'selected_for_qwen': sum(row['selected_for_qwen'] is True for row in rows),
        'selected_user_ids': protocol['selection_policy']['selected_users'],
        'history_length_rule': protocol['selection_policy']['history_definition'],
        'protocol_hash': protocol['protocol_hash'],
        'labels_were_not_used_to_select_users': True,
    }
    (output_dir / 'selection_manifest.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dict(manifest, preparation=result)


def ensure_run_manifest(output_dir: Path, protocol: dict) -> None:
    manifest_path = output_dir / 'run_manifest.json'
    manifest = {
        'study': 'April selective Qwen vs RRF',
        'split': 'april_selective',
        'protocol_hash': protocol['protocol_hash'],
        'source_frozen_inputs_sha256': experiment.sha256_file(
            output_dir / 'frozen_inputs.jsonl'),
        'runner_sha256': experiment.sha256_file(Path(__file__).resolve()),
        'model': protocol['model_id'],
        'model_revision': protocol['model_revision'],
        'backend': 'pytorch',
        'dtype': 'torch.float16',
        'decoding': {
            'do_sample': False,
            'num_beams': 1,
            'max_new_tokens': protocol['max_new_tokens'],
            'context_limit': protocol['context_limit'],
        },
        'constraint': 'lm-format-enforcer==0.11.3',
        'json_schema': JSON_SCHEMA,
        'selected_user_count': QWEN_USER_COUNT,
        'block_size': BLOCK_SIZE,
    }
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError('Output directory belongs to different April inputs/settings')
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                 encoding='utf-8')


def worker(output_dir: Path, model_dir: Path, device: str, max_users: int) -> int:
    protocol, rows = load_frozen(output_dir)
    selected_rows = [row for row in rows if row['selected_for_qwen'] is True]
    response_path = output_dir / 'responses.jsonl'
    existing = experiment.read_jsonl(response_path)
    if any(row.get('protocol_hash') != protocol['protocol_hash'] for row in existing):
        raise ValueError('Existing responses belong to a different April protocol')
    completed = {row['user_id'] for row in existing}
    pending = [row for row in selected_rows if row['user_id'] not in completed][:max_users]
    if not pending:
        return 0

    load_started = time.perf_counter()
    generator = experiment.Session1Generator(model_dir, device)
    model_load_seconds = time.perf_counter() - load_started
    constraint_started = time.perf_counter()
    prefix_allowed_tokens_fn = make_prefix_allowed_tokens_fn(generator.tokenizer)
    constraint_setup_seconds = time.perf_counter() - constraint_started
    generation_seconds_total = 0.0
    block_started = time.perf_counter()

    for row in pending:
        uid = row['user_id']
        try:
            result = generator.generate(
                row['prompt'], protocol['max_new_tokens'],
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn)
            raw = result['text']
            ranking, failure = experiment.parse_alias_response(
                raw, row['alias_to_id'], row['rrf_top10'])
            if result['input_tokens'] + protocol['max_new_tokens'] > protocol['context_limit']:
                ranking, failure = list(row['rrf_top10']), 'oversized_context'
            seconds = float(result['seconds'])
            generation_seconds_total += seconds
            response = {
                'user_id': uid,
                'protocol_hash': protocol['protocol_hash'],
                'prompt_sha256': row['prompt_sha256'],
                'raw_response': raw,
                'input_tokens': result['input_tokens'],
                'output_tokens': result['output_tokens'],
                'generation_seconds': seconds,
                'backend': 'torch',
                'ranked_ids': ranking,
                'used_rrf_fallback': failure is not None,
                'failure_reason': failure,
            }
        except Exception as error:  # One failed attempt is recorded; no retry.
            reason = ('oversized_context' if isinstance(error, ValueError) and
                      str(error) == 'oversized_context' else
                      f'generation_error:{type(error).__name__}:{error}')
            response = {
                'user_id': uid,
                'protocol_hash': protocol['protocol_hash'],
                'prompt_sha256': row['prompt_sha256'],
                'raw_response': None,
                'input_tokens': None,
                'output_tokens': None,
                'generation_seconds': None,
                'backend': 'torch',
                'ranked_ids': list(row['rrf_top10']),
                'used_rrf_fallback': True,
                'failure_reason': reason,
            }
        experiment.append_jsonl(response_path, response)

    experiment.append_jsonl(output_dir / 'block_timings.jsonl', {
        'user_ids': [row['user_id'] for row in pending],
        'model_load_seconds': model_load_seconds,
        'constraint_setup_seconds': constraint_setup_seconds,
        'generation_seconds_total': generation_seconds_total,
        'worker_wall_seconds': time.perf_counter() - block_started,
        'device': generator.device,
        'dtype': 'torch.float16',
    })
    return 0


def compare(output_dir: Path, output_path: Path | None = None) -> dict:
    protocol, rows = load_frozen(output_dir)
    response_rows = experiment.read_jsonl(output_dir / 'responses.jsonl')
    selected_users = set(protocol['selection_policy']['selected_users'])
    indexed = {}
    for response in response_rows:
        uid = response.get('user_id')
        if uid not in selected_users or uid in indexed:
            raise ValueError('Responses contain an unselected or duplicate user')
        if response.get('protocol_hash') != protocol['protocol_hash']:
            raise ValueError('Response protocol hash mismatch')
        indexed[uid] = response
    if set(indexed) != selected_users:
        raise ValueError('Cannot compare until all 20 selected users have a response')

    label_rows = experiment.read_jsonl(output_dir / 'labels.jsonl')
    labels = {row['user_id']: set(row['relevant_ids']) for row in label_rows}
    users = protocol['users']
    if len(labels) != len(label_rows) or set(labels) != set(users):
        raise ValueError('April labels do not cover the frozen 100-user cohort')

    methods = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
               'rrf', 'qwen_top20_history')
    per_user = []
    failure_counts = Counter()
    for frozen in rows:
        uid = frozen['user_id']
        rrf = list(frozen['rrf_top10'])
        response = indexed.get(uid)
        if response is None:
            selective = rrf
            used_model = False
            failure_reason = None
            raw_present = False
        else:
            if response['prompt_sha256'] != frozen['prompt_sha256']:
                raise ValueError(f'{uid}: prompt hash differs from frozen input')
            selective = response['ranked_ids']
            used_model = True
            failure_reason = response.get('failure_reason')
            raw_present = isinstance(response.get('raw_response'), str)
            if response.get('used_rrf_fallback'):
                failure_counts[failure_reason or 'unspecified'] += 1
            if raw_present:
                reparsed, parse_failure = experiment.parse_alias_response(
                    response['raw_response'], frozen['alias_to_id'], rrf)
                if reparsed != selective:
                    raise ValueError(f'{uid}: saved decision differs from strict revalidation')
                if bool(parse_failure) != response['used_rrf_fallback'] or parse_failure != failure_reason:
                    raise ValueError(f'{uid}: saved parser failure reason does not match')
            elif not response.get('used_rrf_fallback') or selective != rrf:
                raise ValueError(f'{uid}: missing raw output must use the RRF fallback')

        rankings = dict(frozen['baseline_rankings'])
        rankings['rrf'] = rrf
        rankings['qwen_top20_history'] = selective
        truth = labels[uid]
        ndcgs = {}
        for method in methods:
            ranking = rankings[method]
            allowed = frozen['pool_ids'] if method in ('rrf', 'qwen_top20_history') else ranking
            experiment.starter.validate_ranking(ranking, allowed)
            ndcgs[method] = experiment.starter.ndcg10(ranking, truth)
        per_user.append({
            'user_id': uid,
            'history_distinct_buy_assets': frozen['history_distinct_buy_assets'],
            'selected_for_qwen': used_model,
            'relevant_count': len(truth),
            'qwen_raw_response_present': raw_present,
            'qwen_used_rrf_fallback': bool(response and response.get('used_rrf_fallback')),
            'qwen_failure_reason': failure_reason,
            'ndcg_at_10': ndcgs,
            'rrf_top10': rrf,
            'selective_top10': selective,
        })

    metrics = {
        method: experiment.starter.aggregate([{
            'user_id': row['user_id'],
            'relevant_count': row['relevant_count'],
            'ndcg_at_10': row['ndcg_at_10'][method],
        } for row in per_user])
        for method in methods
    }
    selected_rows = [row for row in per_user if row['selected_for_qwen']]
    timings = experiment.read_jsonl(output_dir / 'block_timings.jsonl')
    report = {
        'split': 'april_selective',
        'cutoff': protocol['cutoff'],
        'label_window': protocol['label_window'],
        'protocol_hash': protocol['protocol_hash'],
        'users': len(users),
        'selected_users': len(selected_rows),
        'model_attempts': len(response_rows),
        'calls_saved_vs_full_cohort': len(users) - len(response_rows),
        'call_reduction_fraction': (len(users) - len(response_rows)) / len(users),
        'selected_user_ids': protocol['selection_policy']['selected_users'],
        'history_lengths_selected': [row['history_distinct_buy_assets'] for row in selected_rows],
        'qwen_valid_responses': sum(row['qwen_raw_response_present'] and
                                    not row['qwen_used_rrf_fallback']
                                    for row in selected_rows),
        'qwen_rrf_fallbacks': sum(row['qwen_used_rrf_fallback'] for row in selected_rows),
        'qwen_fallback_reasons': dict(failure_counts),
        'model_load_seconds_total': sum(float(row['model_load_seconds']) for row in timings),
        'constraint_setup_seconds_total': sum(
            float(row['constraint_setup_seconds']) for row in timings),
        'generation_seconds_total': sum(float(row['generation_seconds_total'])
                                        for row in timings),
        'metrics': metrics,
        'per_user': per_user,
    }
    output_path = output_path or output_dir / 'comparison.json'
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                           encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'per_user'},
                     ensure_ascii=False, indent=2))
    return report


def run(output_dir: Path, model_dir: Path, device: str, block_size: int,
        max_new_users: int = 0) -> dict:
    protocol, rows = load_frozen(output_dir)
    ensure_run_manifest(output_dir, protocol)
    if block_size < 1 or block_size > 10:
        raise ValueError('Use a block size from 1 to 10')
    if max_new_users < 0:
        raise ValueError('--max-new-users must be >= 0')
    response_path = output_dir / 'responses.jsonl'
    initial = len(experiment.read_jsonl(response_path))
    target = max_new_users or QWEN_USER_COUNT
    if initial > QWEN_USER_COUNT:
        raise ValueError('Response log contains more than the 20 selected users')

    while True:
        completed = {row['user_id'] for row in experiment.read_jsonl(response_path)}
        pending = [row for row in rows if row['selected_for_qwen'] and
                   row['user_id'] not in completed]
        new_completed = len(completed) - initial
        if not pending or new_completed >= target:
            break
        count = min(block_size, len(pending), target - new_completed)
        command = [
            sys.executable, str(Path(__file__).resolve()), 'worker',
            '--output-dir', str(output_dir), '--model-dir', str(model_dir),
            '--device', device, '--max-users', str(count),
        ]
        result = subprocess.run(command, check=False)
        if result.returncode:
            raise RuntimeError(f'April Qwen worker exited with status {result.returncode}')

    responses = experiment.read_jsonl(response_path)
    completed = {row['user_id'] for row in responses}
    state = {
        'status': 'completed' if len(completed) == QWEN_USER_COUNT else 'partial',
        'protocol_hash': protocol['protocol_hash'],
        'selected_users': QWEN_USER_COUNT,
        'completed_responses': len(completed),
        'pending_responses': QWEN_USER_COUNT - len(completed),
        'new_responses_this_invocation': len(completed) - initial,
        'block_size': block_size,
    }
    (output_dir / 'run_state.json').write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if state['status'] == 'completed':
        compare(output_dir)
    else:
        print(json.dumps(state, ensure_ascii=False, indent=2))
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Freeze 100 April users and the 20-user gate')
    prep.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    prep.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    run_parser = commands.add_parser('run', help='Run selected Qwen calls, then compare with RRF')
    run_parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    run_parser.add_argument('--model-dir', type=Path, default=experiment.MODEL_DEFAULT)
    run_parser.add_argument('--device', choices=['auto', 'cuda', 'mps'], default='auto')
    run_parser.add_argument('--block-size', type=int, default=BLOCK_SIZE)
    run_parser.add_argument('--max-new-users', type=int, default=0,
                            help='Limit this invocation for a smoke test; 0 runs all pending users')
    compare_parser = commands.add_parser('compare', help='Recompute metrics from saved responses')
    compare_parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    worker_parser = commands.add_parser('worker', help=argparse.SUPPRESS)
    worker_parser.add_argument('--output-dir', type=Path, required=True)
    worker_parser.add_argument('--model-dir', type=Path, required=True)
    worker_parser.add_argument('--device', choices=['auto', 'cuda', 'mps'], required=True)
    worker_parser.add_argument('--max-users', type=int, required=True)
    args = parser.parse_args()

    if args.command == 'prepare':
        result = prepare(args.data_dir, args.output_dir)
        print(json.dumps(result['preparation'], ensure_ascii=False, indent=2))
    elif args.command == 'run':
        run(args.output_dir, args.model_dir, args.device, args.block_size,
            args.max_new_users)
    elif args.command == 'compare':
        compare(args.output_dir)
    else:
        raise SystemExit(worker(args.output_dir, args.model_dir, args.device, args.max_users))


if __name__ == '__main__':
    main()
