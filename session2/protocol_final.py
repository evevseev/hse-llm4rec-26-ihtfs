#!/usr/bin/env python3
# Generated with an AI assistant.
"""Build a protocol-sized final submission with a protected recency prefix."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import io
import json
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SESSION2 = Path(__file__).resolve().parent
SESSION3 = ROOT / 'session3'
sys.path.insert(0, str(SESSION2))
sys.path.insert(0, str(SESSION3))

import experiment
from json_constraint import make_prefix_allowed_tokens_fn


DEFAULT_DATA = ROOT / 'data' / 'FAR-Trans'
DEFAULT_OUTPUT = SESSION2 / 'outputs' / 'protocol_final'
METHOD_NAME = 'recency_prefix_selective'
GATE_PERCENT = 20
TOP_K = 10
BLOCK_SIZE = 5
DEVELOPMENT_RESULT = ROOT / 'results' / 'recency_prefix_development.json'
DEVELOPMENT_PLAN = SESSION2 / 'recency_check_plan.txt'


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return experiment.sha256_file(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n'
                                 for row in rows), encoding='utf-8')
    temporary.replace(path)


def gate_size(user_count: int) -> int:
    return user_count * GATE_PERCENT // 100


def needs_model_call(gate_selected: bool, recency_prefix: list[str], k: int = TOP_K) -> bool:
    return gate_selected and len(recency_prefix) < k


def actual_model_generate_invocations(rows: list[dict]) -> int:
    return sum(row['model_generate_invocations'] for row in rows)


def fill_after_prefix(prefix: list[str], tail: list[str], k: int = TOP_K) -> list[str]:
    """Keep the fixed recency prefix, then append unseen IDs in tail order."""
    result = list(prefix[:k])
    if len(result) == k:
        return result
    seen = set(result)
    for isin in tail:
        if isin not in seen:
            result.append(isin)
            seen.add(isin)
            if len(result) == k:
                break
    if len(result) != k:
        raise ValueError(f'Could not fill Top-{k} from the supplied tail')
    return result


def finalize_user_ranking(frozen: dict, response: dict | None
                          ) -> tuple[list[str], list[str], str, str | None]:
    """Apply a saved model response (or the no-call path) to one user's prefix."""
    prefix, rrf = frozen['recency_prefix'], frozen['rrf_top10']
    control = fill_after_prefix(prefix, rrf)
    if not frozen['call_required']:
        if response is not None:
            raise ValueError('A user without prefix room must not have a model response')
        return control, control, 'rrf_no_call', 'no_model_call'
    if response is None:
        raise ValueError('A call-required user is missing its saved response')
    raw = response.get('raw_response')
    if raw is None:
        if (not response.get('used_rrf_fallback') or response.get('ranked_ids') != rrf
                or not response.get('failure_reason') or response.get('parser_accepted')):
            raise ValueError('Missing model output must use RRF fallback')
        return control, control, 'rrf_fallback', response.get('failure_reason')
    qwen_order, failure = experiment.parse_alias_response(raw, frozen['alias_to_id'], rrf)
    if qwen_order != response.get('ranked_ids') or failure != response.get('failure_reason'):
        raise ValueError('Saved parser decision does not reproduce')
    if (bool(failure) != bool(response.get('used_rrf_fallback')) or
            response.get('parser_accepted') != (failure is None)):
        raise ValueError('Saved fallback flag does not match parser result')
    if failure:
        return control, control, 'rrf_fallback', failure
    return fill_after_prefix(prefix, qwen_order), control, 'qwen_fill', None


def _read_protocol(protocol_path: Path, data_dir: Path) -> dict:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    required = ('cutoff', 'end_exclusive', 'cohort', 'users_file', 'source_sha256', 'k')
    missing = [key for key in required if key not in protocol]
    if missing:
        raise ValueError(f'Protocol is missing required fields: {missing}')
    if int(protocol['k']) != TOP_K:
        raise ValueError('This frozen reranking prompt and evaluator contract require k=10')

    if protocol.get('repeat_allowed') is False:
        raise ValueError('This method requires repeat purchases to be eligible')
    cutoff = date.fromisoformat(protocol['cutoff'])
    if 'horizon_days' in protocol:
        horizon = int(protocol['horizon_days'])
        computed_end = (cutoff + timedelta(days=horizon)).isoformat()
        if computed_end != protocol['end_exclusive']:
            raise ValueError('Protocol end_exclusive disagrees with cutoff and horizon_days')
    else:
        horizon = (date.fromisoformat(protocol['end_exclusive']) - cutoff).days
    if horizon <= 0:
        raise ValueError('Protocol evaluation horizon must be positive')

    users_file = protocol_path.parent / protocol['users_file']
    users_bytes = users_file.read_bytes()
    users_hash = sha256_bytes(users_bytes)
    expected_users_hash = protocol.get('users_sha256')
    if expected_users_hash and users_hash != expected_users_hash:
        raise ValueError('Official user-list SHA-256 does not match protocol')
    users = [line.strip() for line in users_bytes.decode('utf-8-sig').splitlines() if line.strip()]
    if len(users) != len(set(users)):
        raise ValueError('Official user list contains duplicate IDs')
    expected_count = protocol.get('users')
    if isinstance(expected_count, int) and len(users) != expected_count:
        raise ValueError('Official user-list size does not match protocol')
    if isinstance(expected_count, list) and users != expected_count:
        raise ValueError('Official user list does not match protocol users')
    if not users:
        raise ValueError('Official user list is empty')

    source_hashes = protocol['source_sha256']
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError('Protocol source_sha256 must list the source data files')
    for name, expected in source_hashes.items():
        if sha256_file(data_dir / name) != expected:
            raise ValueError(f'Dataset SHA-256 does not match protocol: {name}')

    assets, profiles, history, _truth, end, excluded = experiment.starter.load_data(
        data_dir, protocol['cutoff'], horizon)
    if end != protocol['end_exclusive']:
        raise ValueError('Loaded data window end does not match protocol')
    if 'eligible_assets' in protocol and len(assets) != protocol['eligible_assets']:
        raise ValueError('Eligible-asset count does not match protocol')
    if any(uid not in profiles for uid in users):
        raise ValueError('User list contains an ID without an as-of-cutoff profile')
    if protocol['cohort'] == 'warm' and any(not history.get(uid) for uid in users):
        raise ValueError('Warm-user protocol contains a user without pre-cutoff history')

    return {
        'protocol': protocol,
        'protocol_bytes': protocol_bytes,
        'protocol_sha256': sha256_bytes(protocol_bytes),
        'data_dir': data_dir,
        'users_file': users_file,
        'users_bytes': users_bytes,
        'users_sha256': users_hash,
        'users': users,
        'assets': assets,
        'profiles': profiles,
        'history': history,
        'excluded_rows': excluded,
        'horizon_days': horizon,
    }


def build_inputs(context: dict) -> tuple[list[dict], list[str]]:
    protocol = context['protocol']
    users = context['users']
    assets = context['assets']
    profiles = context['profiles']
    history = context['history']
    cutoff = protocol['cutoff']
    qwen_count = gate_size(len(users))
    gate_users, history_lengths = experiment.select_long_history_users(users, history, qwen_count)
    gate_set = set(gate_users)

    features = {isin: experiment.starter.tokens(row) for isin, row in assets.items()}
    popularity = experiment.starter.popularity_scores(history, assets)
    contexts, baselines = experiment.starter.contexts_for(
        users, assets, profiles, history, features, popularity, cutoff, 50, False)
    events = experiment.starter.scan_recent_events(context['data_dir'], cutoff, assets)
    recency_rankings = experiment.starter.recency_rankings(contexts, popularity, events, k=TOP_K)
    for uid in users:
        baselines[uid].update(recency_rankings[uid])

    template_path = SESSION2 / 'prompts' / 'rerank.txt'
    template = template_path.read_text(encoding='utf-8')
    rng = random.Random(experiment.ALIAS_SEED)
    frozen_rows = []
    for uid in users:
        eligible = set(contexts[uid]['eligible_asset_ids'])
        counts = history.get(uid, Counter())
        popularity_order = experiment.starter.order({i: popularity[i] for i in eligible})
        cbf_scores = experiment.starter.content_scores(counts, features)
        if not any(cbf_scores[i] for i in eligible):
            cbf_scores = popularity
        cbf_order = experiment.starter.order({i: cbf_scores[i] for i in eligible})
        latest_buy_order = experiment.make_latest_buy_ranking(
            events.get(uid, []), eligible, popularity_order)
        pool, ranks, scores = experiment.build_pool({
            'latest_buy': latest_buy_order,
            'cbf': cbf_order,
            'popularity': popularity_order,
        })

        # Use the complete pre-cutoff history for the 20% gate; the prompt itself
        # remains capped at the existing 20 recent items.
        last_buys = {}
        for timestamp, isin, kind in events.get(uid, []):
            if kind == 'Buy' and isin in eligible and (
                    isin not in last_buys or timestamp > last_buys[isin]):
                last_buys[isin] = timestamp
        history_items = sorted(last_buys,
                               key=lambda isin: (-date.fromisoformat(last_buys[isin]).toordinal(), isin))[:20]
        prefix = history_items[:TOP_K]
        if not set(prefix) <= set(pool):
            raise ValueError('A protected purchase falls outside the candidate pool')
        alias_assets = set(pool) | set(history_items)
        id_to_alias, _all_alias_to_id = experiment.make_alias_map(list(alias_assets), rng)
        alias_to_id = {id_to_alias[isin]: isin for isin in pool}
        history_rows = [{
            'asset_alias': id_to_alias[isin],
            'buy_count': counts[isin],
            'days_since_last_buy': (date.fromisoformat(cutoff) -
                                    date.fromisoformat(last_buys[isin])).days,
            'feature_tokens': features[isin],
        } for isin in history_items]
        candidate_rows = [{
            'candidate_alias': id_to_alias[isin],
            'feature_tokens': features[isin],
            'rank_latest_buy': ranks[isin]['latest_buy'],
            'rank_cbf': ranks[isin]['cbf'],
            'rank_popularity': ranks[isin]['popularity'],
        } for isin in pool]
        # Preserve the established canonical prompt order; no candidate shuffle.
        candidate_rows.sort(key=lambda row: row['candidate_alias'])
        rrf = sorted(pool, key=lambda isin: (-scores[isin], id_to_alias[isin]))[:TOP_K]
        baseline_rankings = {name: baselines[uid][name] for name in (
            'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')}
        prompt = experiment.make_prompt(history_rows, candidate_rows, template)
        control = fill_after_prefix(prefix, rrf)
        frozen_rows.append({
            'user_id': uid,
            'history_distinct_assets': history_lengths[uid],
            'gate_selected': uid in gate_set,
            'call_required': needs_model_call(uid in gate_set, prefix),
            'eligible_asset_ids': sorted(eligible),
            'candidate_order': [row['candidate_alias'] for row in candidate_rows],
            'candidate_order_sha256': sha256_bytes(json.dumps(
                [row['candidate_alias'] for row in candidate_rows], separators=(',', ':')).encode()),
            'pool_ids': pool,
            'pool_sha256': sha256_bytes(json.dumps(pool, separators=(',', ':')).encode()),
            'alias_to_id': alias_to_id,
            'recency_prefix': prefix,
            'rrf_top10': rrf,
            'control_top10': control,
            'baseline_rankings': baseline_rankings,
            'prompt': prompt,
            'prompt_sha256': sha256_bytes(prompt.encode('utf-8')),
        })
    return frozen_rows, gate_users


def prepare(protocol_path: Path, data_dir: Path, output_dir: Path) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Refusing to overwrite an output directory with run artifacts')
    context = _read_protocol(protocol_path, data_dir)
    frozen_rows, gate_users = build_inputs(context)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'protocol.json').write_bytes(context['protocol_bytes'])
    (output_dir / 'official_users.txt').write_bytes(context['users_bytes'])
    write_jsonl(output_dir / 'frozen_inputs.jsonl', frozen_rows)
    dev_evidence = {
        'result_sha256': sha256_file(DEVELOPMENT_RESULT),
        'plan_sha256': sha256_file(DEVELOPMENT_PLAN),
        'adopt_recency_prefix': read_json(DEVELOPMENT_RESULT)['adopt_recency_prefix'],
    }
    call_users = [row['user_id'] for row in frozen_rows if row['call_required']]
    selection = {
        'protocol_sha256': context['protocol_sha256'],
        'users': len(context['users']),
        'gate_percent': GATE_PERCENT,
        'gate_user_count': len(gate_users),
        'gate_users_by_history': gate_users,
        'history_definition': 'distinct eligible assets bought strictly before cutoff',
        'gate_tie_break': 'official users file order',
        'call_required_user_count': len(call_users),
        'call_required_users': call_users,
        'no_call_full_prefix_users': [row['user_id'] for row in frozen_rows
                                      if row['gate_selected'] and not row['call_required']],
        'recency_prefix': 'up to 10 distinct eligible past Buy assets, latest date first; ties by ISIN',
        'qwen_fill': 'accepted Qwen order after removing IDs already in recency prefix',
        'fallback_fill': 'RRF order after removing IDs already in recency prefix',
        'matched_control': 'same recency prefix followed by RRF for every user',
        'candidate_prompt_order': 'canonical alias order from existing runner; unchanged',
        'development_evidence': dev_evidence,
        'prompt_template_sha256': sha256_file(experiment.PROMPT_PATH),
    }
    write_json(output_dir / 'selection_manifest.json', selection)
    preparation = {
        'protocol_filename': protocol_path.name,
        'commit': experiment._git_revision(ROOT),
        'protocol_sha256': context['protocol_sha256'],
        'source_sha256': context['protocol']['source_sha256'],
        'users_file_sha256': context['users_sha256'],
        'python': sys.version.split()[0],
        'official_user_count': len(context['users']),
        'eligible_asset_count': len(context['assets']),
        'selected_gate_count': len(gate_users),
        'call_required_count': len(call_users),
        'excluded_rows': context['excluded_rows'],
        'runner_sha256': sha256_file(Path(__file__).resolve()),
        'experiment_sha256': sha256_file(Path(experiment.__file__).resolve()),
        'frozen_inputs_sha256': sha256_file(output_dir / 'frozen_inputs.jsonl'),
        'selection_manifest_sha256': sha256_file(output_dir / 'selection_manifest.json'),
        'official_users_snapshot_sha256': sha256_file(output_dir / 'official_users.txt'),
    }
    write_json(output_dir / 'prepare_manifest.json', preparation)
    print(json.dumps(preparation, ensure_ascii=False, indent=2))
    return preparation


def load_frozen(output_dir: Path) -> tuple[dict, dict, list[dict]]:
    protocol_bytes = (output_dir / 'protocol.json').read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_sha = sha256_bytes(protocol_bytes)
    selection = read_json(output_dir / 'selection_manifest.json')
    preparation = read_json(output_dir / 'prepare_manifest.json')
    rows = experiment.read_jsonl(output_dir / 'frozen_inputs.jsonl')
    users = [row['user_id'] for row in rows]
    if len(users) != preparation['official_user_count'] or len(users) != len(set(users)):
        raise ValueError('Frozen input users do not match preparation manifest')
    if selection.get('protocol_sha256') != protocol_sha:
        raise ValueError('Selection manifest belongs to a different protocol')
    for name, expected in (
            ('runner_sha256', sha256_file(Path(__file__).resolve())),
            ('experiment_sha256', sha256_file(Path(experiment.__file__).resolve())),
            ('frozen_inputs_sha256', sha256_file(output_dir / 'frozen_inputs.jsonl')),
            ('selection_manifest_sha256', sha256_file(output_dir / 'selection_manifest.json')),
            ('official_users_snapshot_sha256', sha256_file(output_dir / 'official_users.txt'))):
        if preparation.get(name) != expected:
            raise ValueError(f'Prepared artifact changed: {name}')
    gate_count = gate_size(len(rows))
    ordered = sorted(enumerate(rows),
                     key=lambda pair: (-pair[1]['history_distinct_assets'], pair[0]))
    expected_gate = [row['user_id'] for _, row in ordered[:gate_count]]
    if selection.get('gate_users_by_history') != expected_gate:
        raise ValueError('Frozen gate is not the top 20% by pre-cutoff history')
    if {r['user_id'] for r in rows if r['gate_selected']} != set(expected_gate):
        raise ValueError('Frozen routing flags do not match the gate')
    expected_calls = [row['user_id'] for row in rows if row['call_required']]
    if expected_calls != selection.get('call_required_users'):
        raise ValueError('Call-required users differ from frozen selection')
    for row in rows:
        if sha256_bytes(row['prompt'].encode('utf-8')) != row['prompt_sha256']:
            raise ValueError(f"{row['user_id']}: frozen prompt hash mismatch")
        if bool(row['call_required']) != needs_model_call(
                row['gate_selected'], row['recency_prefix']):
            raise ValueError(f"{row['user_id']}: call gate does not match prefix length")
    return protocol, selection, rows


def worker(output_dir: Path, model_dir: Path, device: str, max_users: int) -> int:
    _protocol, _selection, rows = load_frozen(output_dir)
    response_path = output_dir / 'responses.jsonl'
    existing = experiment.read_jsonl(response_path)
    completed = {row['user_id'] for row in existing}
    pending = [row for row in rows if row['call_required'] and
               row['user_id'] not in completed][:max_users]
    if not pending:
        return 0

    load_started = time.perf_counter()
    generator = experiment.Session1Generator(model_dir, device)
    model_load_seconds = time.perf_counter() - load_started
    constraint_started = time.perf_counter()
    prefix_allowed_tokens_fn = make_prefix_allowed_tokens_fn(generator.tokenizer)
    constraint_setup_seconds = time.perf_counter() - constraint_started
    generation_seconds = 0.0
    model_generate_calls = 0
    original_generate = generator.model.generate

    def counted_generate(*args, **kwargs):
        nonlocal model_generate_calls
        model_generate_calls += 1
        return original_generate(*args, **kwargs)

    generator.model.generate = counted_generate
    block_started = time.perf_counter()
    for frozen in pending:
        calls_before = model_generate_calls
        try:
            result = generator.generate(
                frozen['prompt'], experiment.MAX_NEW_TOKENS,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn)
            raw = result['text']
            parsed, failure = experiment.parse_alias_response(
                raw, frozen['alias_to_id'], frozen['rrf_top10'])
            generation_seconds += float(result['seconds'])
            response = {
                'user_id': frozen['user_id'],
                'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
                'prompt_sha256': frozen['prompt_sha256'],
                'candidate_order_sha256': frozen['candidate_order_sha256'],
                'model_generate_invocations': model_generate_calls - calls_before,
                'raw_response': raw,
                'raw_response_sha256': sha256_bytes(raw.encode('utf-8')),
                'input_tokens': result['input_tokens'],
                'output_tokens': result['output_tokens'],
                'generation_seconds': result['seconds'],
                'ranked_ids': parsed,
                'parser_accepted': failure is None,
                'failure_reason': failure,
                'used_rrf_fallback': failure is not None,
            }
        except Exception as error:
            oversized = isinstance(error, ValueError) and str(error) == 'oversized_context'
            reason = 'oversized_context' if oversized else f'generation_error:{type(error).__name__}:{error}'
            response = {
                'user_id': frozen['user_id'],
                'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
                'prompt_sha256': frozen['prompt_sha256'],
                'candidate_order_sha256': frozen['candidate_order_sha256'],
                'model_generate_invocations': model_generate_calls - calls_before,
                'raw_response': None,
                'raw_response_sha256': None,
                'input_tokens': None,
                'output_tokens': None,
                'generation_seconds': None,
                'ranked_ids': list(frozen['rrf_top10']),
                'parser_accepted': False,
                'failure_reason': reason,
                'used_rrf_fallback': True,
            }
        experiment.append_jsonl(response_path, response)

    experiment.append_jsonl(output_dir / 'block_timings.jsonl', {
        'user_ids': [row['user_id'] for row in pending],
        'model_load_seconds': model_load_seconds,
        'constraint_setup_seconds': constraint_setup_seconds,
        'generation_seconds_total': generation_seconds,
        'worker_wall_seconds': time.perf_counter() - block_started,
        'device': generator.device,
        'dtype': 'torch.float16',
        'model_runtime': {k: v for k, v in generator.metadata.items() if k != 'local_path'},
    })
    return 0


def render_csv(users: list[str], rankings: dict[str, list[str]],
               eligible_by_user: dict[str, set[str]]) -> tuple[bytes, dict[str, str]]:
    if set(rankings) != set(users) or set(eligible_by_user) != set(users):
        raise ValueError('Final rankings must cover exactly the protocol users')
    output = io.StringIO(newline='')
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
    user_line_hashes = {}
    for uid in users:
        experiment.starter.validate_ranking(rankings[uid], eligible_by_user[uid])
        group = io.StringIO(newline='')
        csv.writer(group, lineterminator='\n').writerows(
            (METHOD_NAME, uid, rank, isin) for rank, isin in enumerate(rankings[uid], 1))
        text = group.getvalue()
        user_line_hashes[uid] = sha256_bytes(text.encode('utf-8'))
        output.write(text)
    return output.getvalue().encode('utf-8'), user_line_hashes


def finalize(output_dir: Path) -> dict:
    protocol, selection, rows = load_frozen(output_dir)
    response_rows = experiment.read_jsonl(output_dir / 'responses.jsonl')
    call_users = {row['user_id'] for row in rows if row['call_required']}
    response_by_user = {}
    for response in response_rows:
        uid = response.get('user_id')
        if uid not in call_users or uid in response_by_user:
            raise ValueError('Response log contains an unexpected or duplicate user')
        if response.get('protocol_sha256') != sha256_file(output_dir / 'protocol.json'):
            raise ValueError('Response protocol hash mismatch')
        response_by_user[uid] = response
    if set(response_by_user) != call_users:
        raise ValueError('Cannot finalize until every required call has a saved response')

    final_rankings, control_rows, inference_rows = {}, [], []
    eligible_by_user = {}
    fallback_counts = Counter()
    for frozen in rows:
        uid = frozen['user_id']
        eligible_by_user[uid] = set(frozen['eligible_asset_ids'])
        response = response_by_user.get(uid)
        raw = response.get('raw_response') if response else None
        if response:
            if response.get('prompt_sha256') != frozen['prompt_sha256']:
                raise ValueError(f'{uid}: response prompt hash mismatch')
            if response.get('candidate_order_sha256') != frozen['candidate_order_sha256']:
                raise ValueError(f'{uid}: candidate prompt order changed')
            if isinstance(raw, str) and response.get('raw_response_sha256') != sha256_bytes(raw.encode('utf-8')):
                raise ValueError(f'{uid}: raw response checksum mismatch')
        served, control, source, parser_failure = finalize_user_ranking(frozen, response)
        if response and parser_failure:
            fallback_counts[parser_failure] += 1
        experiment.starter.validate_ranking(served, eligible_by_user[uid])
        experiment.starter.validate_ranking(control, eligible_by_user[uid])
        final_rankings[uid] = served
        control_rows.append({
            'user_id': uid,
            'method': 'recency_prefix_rrf_control',
            'recency_prefix': frozen['recency_prefix'],
            'ranking': control,
        })
        inference_rows.append({
            'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
            'user_id': uid,
            'method': METHOD_NAME,
            'gate_selected_by_history': frozen['gate_selected'],
            'prefix_length': len(frozen['recency_prefix']),
            'call_required': frozen['call_required'],
            'model_generate_invocations': response['model_generate_invocations'] if response else 0,
            'ranking_source': source,
            'prompt_sha256': frozen['prompt_sha256'] if response else None,
            'raw_response_sha256': response.get('raw_response_sha256') if response else None,
            'parser_accepted': response.get('parser_accepted') if response else None,
            'failure_reason': response.get('failure_reason') if response else parser_failure,
            'candidate_order_sha256': frozen['candidate_order_sha256'],
            'served_isins': served,
            'control_isins': control,
        })

    users = [row['user_id'] for row in rows]
    csv_bytes, user_csv_hashes = render_csv(users, final_rankings, eligible_by_user)
    for log in inference_rows:
        log['prediction_rows_sha256'] = user_csv_hashes[log['user_id']]
        log['served_ranking_sha256'] = sha256_bytes(json.dumps(
            log['served_isins'], separators=(',', ':')).encode('utf-8'))
    (output_dir / 'predictions.csv').write_bytes(csv_bytes)
    write_jsonl(output_dir / 'control_rankings.jsonl', control_rows)
    write_jsonl(output_dir / 'inference_log.jsonl', inference_rows)

    settings = read_json(output_dir / 'inference_settings.json')
    timings = experiment.read_jsonl(output_dir / 'block_timings.jsonl')
    calls = actual_model_generate_invocations(response_rows)
    manifest = {
        'status': 'completed',
        'method': METHOD_NAME,
        'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
        'protocol_source': read_json(output_dir / 'prepare_manifest.json')['protocol_filename'],
        'commit': read_json(output_dir / 'prepare_manifest.json')['commit'],
        'cutoff': protocol['cutoff'],
        'end_exclusive': protocol['end_exclusive'],
        'users': len(users),
        'k': protocol['k'],
        'eligible_assets': protocol.get('eligible_assets'),
        'gate_percent': GATE_PERCENT,
        'gate_selected_users': sum(row['gate_selected'] for row in rows),
        'gate_selected_with_prefix_room': len(call_users),
        'skipped_full_prefix_users': sum(row['gate_selected'] and not row['call_required']
                                         for row in rows),
        'model_call_attempts': calls,
        'model_generation_responses': sum(bool(row.get('raw_response')) for row in response_rows),
        'accepted_qwen_fills': sum(not row.get('used_rrf_fallback') for row in response_rows),
        'rrf_fill_fallbacks': dict(fallback_counts),
        'candidate_order_policy': 'unchanged canonical alias order',
        'recency_prefix_rule': selection['recency_prefix'],
        'matched_control': selection['matched_control'],
        'protocol_file_sha256': sha256_file(output_dir / 'protocol.json'),
        'users_file_sha256': sha256_file(output_dir / 'official_users.txt'),
        'frozen_inputs_sha256': sha256_file(output_dir / 'frozen_inputs.jsonl'),
        'responses_sha256': sha256_file(output_dir / 'responses.jsonl') if
            (output_dir / 'responses.jsonl').exists() else None,
        'control_rankings_sha256': sha256_file(output_dir / 'control_rankings.jsonl'),
        'inference_log_sha256': sha256_file(output_dir / 'inference_log.jsonl'),
        'predictions_file': 'predictions.csv',
        'predictions_sha256': sha256_file(output_dir / 'predictions.csv'),
        'prediction_csv_header': ['method', 'user_id', 'rank', 'ISIN'],
        'prediction_rows': len(users) * protocol['k'],
        'method_labels': [METHOD_NAME],
        'settings': settings,
        'runtime_devices': sorted({row['device'] for row in timings}),
        'model_runtime': timings[0]['model_runtime'] if timings else None,
        'model_load_seconds_total': sum(float(row['model_load_seconds']) for row in timings),
        'generation_seconds_total': sum(float(row['generation_seconds_total']) for row in timings),
    }
    write_json(output_dir / 'run_manifest.json', manifest)
    print(json.dumps({key: value for key, value in manifest.items()
                      if key not in ('settings', 'model_runtime')}, indent=2))
    return manifest


def run(output_dir: Path, model_dir: Path, device: str, block_size: int,
        max_new_users: int = 0) -> dict:
    protocol, selection, rows = load_frozen(output_dir)
    if block_size < 1 or block_size > 10:
        raise ValueError('Use a block size from 1 to 10')
    if max_new_users < 0:
        raise ValueError('--max-new-users must be >= 0')
    settings = {
        'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
        'selection_manifest_sha256': sha256_file(output_dir / 'selection_manifest.json'),
        'frozen_inputs_sha256': sha256_file(output_dir / 'frozen_inputs.jsonl'),
        'runner_sha256': sha256_file(Path(__file__).resolve()),
        'model': 'Qwen/Qwen2.5-1.5B-Instruct',
        'model_revision': experiment.MODEL_REVISION,
        'model_dir': model_dir.name,
        'requested_device': device,
        'dtype': 'torch.float16',
        'max_new_tokens': experiment.MAX_NEW_TOKENS,
        'context_limit': experiment.CONTEXT_LIMIT,
        'constraint': 'lm-format-enforcer==0.11.3',
        'method_name': METHOD_NAME,
        'block_size': block_size,
        'gate_percent': GATE_PERCENT,
        'prompt_template_sha256': selection['prompt_template_sha256'],
    }
    settings_path = output_dir / 'inference_settings.json'
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError('Inference settings differ from the saved run settings')
    write_json(settings_path, settings)

    response_path = output_dir / 'responses.jsonl'
    initial = len(experiment.read_jsonl(response_path))
    target = max_new_users or len(selection['call_required_users'])
    while True:
        saved = experiment.read_jsonl(response_path)
        completed = {row['user_id'] for row in saved}
        pending = [row for row in rows if row['call_required'] and row['user_id'] not in completed]
        new_count = len(completed) - initial
        if not pending or new_count >= target:
            break
        count = min(block_size, len(pending), target - new_count)
        command = [sys.executable, str(Path(__file__).resolve()), 'worker',
                   '--output-dir', str(output_dir), '--model-dir', str(model_dir),
                   '--device', device, '--max-users', str(count)]
        result = subprocess.run(command, check=False)
        if result.returncode:
            raise RuntimeError(f'Inference worker exited with status {result.returncode}')

    response_rows = experiment.read_jsonl(response_path)
    response_users = {row['user_id'] for row in response_rows}
    complete = response_users == set(selection['call_required_users'])
    call_attempts = actual_model_generate_invocations(response_rows)
    state = {
        'status': 'completed' if complete else 'partial',
        'protocol_sha256': sha256_file(output_dir / 'protocol.json'),
        'required_response_users': len(selection['call_required_users']),
        'saved_response_users': len(response_users),
        'actual_model_call_attempts': call_attempts,
        'pending_response_users': len(set(selection['call_required_users']) - response_users),
    }
    write_json(output_dir / 'run_state.json', state)
    if complete:
        finalize(output_dir)
    else:
        print(json.dumps(state, indent=2))
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='Read protocol, freeze users, and build prefixes/pools')
    prep.add_argument('--protocol', type=Path, required=True)
    prep.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    prep.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    run_parser = commands.add_parser('run', help='Run required calls and create final predictions.csv')
    run_parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    run_parser.add_argument('--model-dir', type=Path, default=experiment.MODEL_DEFAULT)
    run_parser.add_argument('--device', choices=['auto', 'cuda', 'mps'], default='auto')
    run_parser.add_argument('--block-size', type=int, default=BLOCK_SIZE)
    run_parser.add_argument('--max-new-users', type=int, default=0,
                            help='Limit this invocation; 0 completes all required calls')
    finalize_parser = commands.add_parser('finalize', help='Finalize from a complete saved response log')
    finalize_parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    worker_parser = commands.add_parser('worker', help=argparse.SUPPRESS)
    worker_parser.add_argument('--output-dir', type=Path, required=True)
    worker_parser.add_argument('--model-dir', type=Path, required=True)
    worker_parser.add_argument('--device', choices=['auto', 'cuda', 'mps'], required=True)
    worker_parser.add_argument('--max-users', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.protocol, args.data_dir, args.output_dir)
    elif args.command == 'run':
        with (args.output_dir / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.output_dir, args.model_dir, args.device, args.block_size,
                args.max_new_users)
    elif args.command == 'finalize':
        finalize(args.output_dir)
    else:
        raise SystemExit(worker(args.output_dir, args.model_dir, args.device, args.max_users))


if __name__ == '__main__':
    main()
