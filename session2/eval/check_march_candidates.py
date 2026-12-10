#!/usr/bin/env python3
# Generated with an AI assistant.
"""Check candidate coverage on March 1-30 without fitting or invoking a model."""
import json
import sys
from pathlib import Path

from verify_metrics import ground_truth

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'session2'))
from protocol_final import build_inputs, experiment


def summarize(rows, truth):
    counts = dict(users=len(rows), users_with_purchases=0, users_with_tail_hits=0,
                  user_asset_pairs=0, in_prefix=0, elsewhere_in_pool=0, outside_pool=0)
    for row in rows:
        relevant = truth[row['user_id']]
        prefix, pool = set(row['recency_prefix']), set(row['pool_ids'])
        assert prefix <= pool
        tail_hits = relevant & (pool - prefix)
        counts['users_with_purchases'] += bool(relevant)
        counts['users_with_tail_hits'] += bool(tail_hits)
        counts['user_asset_pairs'] += len(relevant)
        counts['in_prefix'] += len(relevant & prefix)
        counts['elsewhere_in_pool'] += len(tail_hits)
        counts['outside_pool'] += len(relevant - pool)
    assert sum(counts[k] for k in ('in_prefix', 'elsewhere_in_pool', 'outside_pool')) == counts['user_asset_pairs']
    return counts


def main():
    data = ROOT / 'data/FAR-Trans'
    cutoff, end = '2021-03-01', '2021-03-31'
    assets, profiles, history, _, _, _ = experiment.starter.load_data(data, cutoff, 0)
    users = experiment.starter.select_users(profiles, history, 'warm', 100, None)
    rows, _ = build_inputs(dict(data_dir=data, users=users, assets=assets, profiles=profiles,
                                history=history, protocol={'cutoff':cutoff}))
    _, ordered, truth = ground_truth(data, cutoff, end)
    assert [r['user_id'] for r in rows] == users == ordered[:100]
    room = [r for r in rows if len(r['recency_prefix']) < 10]
    return dict(cutoff=cutoff, end_exclusive=end, scope='Development diagnostic only; zero model calls',
                all_users=summarize(rows, truth), users_with_free_slots=summarize(room, truth),
                routed_users=summarize([r for r in rows if r['call_required']], truth))


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
