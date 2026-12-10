# Generated with an AI assistant. Trace the submitted CSV and score its matched control.
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def index(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r['user_id']: r for r in records}
    if len(result) != len(records):
        raise ValueError(f'Duplicate user in {path.name}')
    return result


def ndcg(items, truth):
    if not truth:
        return 0.0
    return (sum(1 / math.log2(rank + 1) for rank, item in enumerate(items, 1) if item in truth)
            / sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(truth)) + 1)))


def verify(package, data, evidence, predictions):
    sys.path.insert(0, str(package / 'far_trans_starter'))
    import starter
    protocol = json.loads((package / 'protocol.json').read_text())
    manifest = json.loads((evidence / 'run_manifest.json').read_text())
    assert digest((package / 'protocol.json').read_bytes()) == manifest['protocol_sha256']
    assert digest(predictions.read_bytes()) == manifest['predictions_sha256']
    for name in ['frozen_inputs', 'responses', 'inference_log']:
        assert digest((evidence / (name + '.jsonl')).read_bytes()) == manifest[name + '_sha256']
    for name, checksum in protocol['source_sha256'].items():
        assert digest((data / name).read_bytes()) == checksum
    assert digest((package / 'users.txt').read_bytes()) == protocol['users_sha256']
    users = (package / 'users.txt').read_text().splitlines()
    assets, _, _, truth, end, _ = starter.load_data(data, protocol['cutoff'], protocol['horizon_days'])
    assert end == protocol['end_exclusive']
    inputs = index(evidence / 'frozen_inputs.jsonl')
    logs = index(evidence / 'inference_log.jsonl')
    replies = index(evidence / 'responses.jsonl')
    assert set(inputs) == set(logs) == set(users) and len(users) == len(set(users)) == protocol['users']
    assert set(replies) == {u for u in users if inputs[u]['call_required']}
    with predictions.open(newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['method','user_id','rank','ISIN']
        rankings = {u: {} for u in users}
        for row in reader:
            ranks = rankings[row['user_id']]
            rank = int(row['rank'])
            assert row['method'] == manifest['method'] and row['ISIN'] in assets and rank not in ranks
            ranks[rank] = row['ISIN']
    changes = []
    scores, controls, active = [], [], []
    different_lists = 0
    for pos, uid in enumerate(users, 1):
        src, log, reply = inputs[uid], logs[uid], replies.get(uid)
        assert sorted(rankings[uid]) == list(range(1,11))
        served = [rankings[uid][i] for i in range(1,11)]
        assert served == log['served_isins'] and len(set(served)) == 10
        assert src['control_top10'] == log['control_isins']
        assert digest(src['prompt'].encode()) == src['prompt_sha256']
        if reply:
            assert src['prompt_sha256'] == reply['prompt_sha256'] == log['prompt_sha256']
            assert digest(reply['raw_response'].encode()) == reply['raw_response_sha256'] == log['raw_response_sha256']
            assert reply['parser_accepted'] == log['parser_accepted']
        control = log['control_isins']
        different_lists += int(served != control)
        relevant = truth.get(uid, set())
        s, c = ndcg(served, relevant), ndcg(control, relevant)
        scores.append(s)
        controls.append(c)
        if relevant:
            active.append(s)
        if s != c:
            changes.append(dict(user_position=pos,user_id=uid,prefix_length=log['prefix_length'],
                                relevant_assets=len(relevant), served_ndcg=s, control_ndcg=c,
                                served_hits=[(i,x) for i,x in enumerate(served,1) if x in relevant],
                                control_hits=[(i,x) for i,x in enumerate(control,1) if x in relevant]))
    return dict(users=len(users), rows=10*len(users),nonempty=len(active),calls=len(replies),
                accepted=sum(r['parser_accepted'] for r in replies.values()),changed_lists=different_lists,
                ndcg=sum(scores)/len(users),nonempty_ndcg=sum(active)/len(active),
                control_ndcg=sum(controls)/len(users),changed_scores=changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('package', 'data', 'evidence', 'predictions'):
        parser.add_argument('--' + arg, type=Path, required=True)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
