#!/usr/bin/env python3
# Generated with an AI assistant.
"""Export evaluator-ready controls from the same frozen inputs as the submitted method."""
import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import protocol_final as runner


def export(run, output):
    _, _, rows = runner.load_frozen(run)
    output.mkdir(parents=True, exist_ok=True)
    names = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
             'rrf', 'prompt_order', 'recency_prefix_rrf_control')
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        with ExitStack() as stack:
            writers = {}
            for name in names:
                stream = stack.enter_context((stage / f'{name}.csv').open('w', newline='', encoding='utf-8'))
                writers[name] = csv.writer(stream, lineterminator='\n')
                writers[name].writerow(['method', 'user_id', 'rank', 'ISIN'])
            for row in rows:
                rankings = dict(row['baseline_rankings'], rrf=row['rrf_top10'],
                                prompt_order=[row['alias_to_id'][a] for a in row['candidate_order'][:10]],
                                recency_prefix_rrf_control=row['control_top10'])
                for name in names:
                    ranking = rankings[name]
                    runner.experiment.starter.validate_ranking(ranking, set(row['eligible_asset_ids']))
                    writers[name].writerows((name, row['user_id'], i, asset)
                                            for i, asset in enumerate(ranking, 1))
        for name in names:
            (stage / f'{name}.csv').replace(output / f'{name}.csv')
    return {'protocol_sha256':runner.sha256_file(run / 'protocol.json'), 'users':len(rows),
            'controls':{name:runner.sha256_file(output / f'{name}.csv') for name in names}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.output), indent=2))
