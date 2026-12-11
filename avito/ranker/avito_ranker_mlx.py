# Generated with an AI assistant. Batch the course prompts and replay through its parser.
import argparse
import hashlib
import json
import time
from importlib.metadata import version
from unittest.mock import patch

from run_avito_course_ranker import MODEL, PACKAGE, REV, ROOT, TEAM, ranker, runtime

OUT = ROOT / 'final/avito_ranker_mlx'
PROMPTS = ROOT / 'final/preflight/avito_ranker_prompts/ranker_prompts.jsonl'
MODEL_ID = 'Qwen/Qwen3-1.7B'
BATCH = 4


def digest(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def generate(limit, use_prefix=False):
    import mlx.core as mx
    from mlx_lm import load
    from avito_prefix_cache import batches, generate_batch, prefill, PREFIX
    started = time.monotonic()
    model, tokenizer = load(str(MODEL), lazy=True)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    tokenizer.eos_token_ids = json.loads((MODEL / 'generation_config.json').read_text())['eos_token_id']
    settings = dict(model=MODEL_ID, revision=REV, device='Metal', dtype='float16',
                    mlx=version('mlx'), mlx_lm=version('mlx-lm'), batch=BATCH, prefill_step_size=512,
                    context_limit=8192, thinking=False, do_sample=False, max_new_tokens=512)
    OUT.mkdir(exist_ok=True)
    manifest = OUT / 'settings.json'
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError('Existing cache has different settings')
    manifest.write_text(json.dumps(settings, indent=2))
    cache = OUT / 'responses'
    cache.mkdir(exist_ok=True)
    rows = read_rows(PROMPTS)
    users = (PACKAGE / 'users.txt').read_text().splitlines()
    assert len(rows) == len(set(users)) == 1000 and set(users) == {r['user_id'] for r in rows}
    unique_prompts = {}
    for row in rows:
        unique_prompts.setdefault(row['prompt'], row)
    rows = list(unique_prompts.values())
    print('unique_prompts', len(rows), flush=True)
    print('load_seconds', round(time.monotonic()-started, 2), flush=True)
    if limit is not None:
        rows = rows[:limit]
    indexed = {digest(row['prompt']): row for row in rows}
    keys = list(indexed)
    sequences = {}
    def encode(key):
        text = tokenizer.apply_chat_template([dict(role='user', content=indexed[key]['prompt'])],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tokenizer.encode(text)

    plan_path = OUT / 'prefix_plan.json'
    if use_prefix:
        if limit is not None:
            raise ValueError('The prefix schedule needs the full list')
        if not plan_path.exists():
            pending = [k for k in keys if not (cache / (k + '.json')).exists()]
            sequences = {k: encode(k) for k in pending}
            hot, cold = batches(list(sequences.values()))
            plan = [{'prefix': PREFIX, 'keys': [pending[i] for i in group]} for group in hot]
            plan.append({'prefix': 0, 'keys': [pending[i] for i in cold]})
            temp = plan_path.with_suffix('.tmp')
            temp.write_text(json.dumps(plan))
            temp.replace(plan_path)
        plan = json.loads(plan_path.read_text())
    else:
        plan = [dict(prefix=0, keys=keys)]
    scheduled = [k for group in plan for k in group['keys']]
    assert len(scheduled) == len(set(scheduled)) and set(scheduled) <= set(indexed)
    assert all((cache / (k + '.json')).exists() for k in set(keys) - set(scheduled))
    done = sum((cache / (k + '.json')).exists() for k in keys)
    for group in plan:
        prefix_state = None
        check_path = OUT / ('prefix_check_' + group['keys'][0] + '.json') if group['prefix'] else None
        reuse = bool(check_path) and (not check_path.exists() or json.loads(check_path.read_text())['match'])
        for offset in range(0, len(group['keys']), BATCH):
            block = group['keys'][offset:offset+BATCH]
            targets = [cache / (k + '.json') for k in block]
            if all(p.exists() for p in targets):
                continue
            encoded = [sequences[k] if k in sequences else encode(k) for k in block]
            valid = [i for i, ids in enumerate(encoded) if len(ids) + 512 <= 8192]
            results = [dict(invalid='Prompt exceeds the fixed context budget; reduce candidate/history count')
                       for _ in block]
            before = time.monotonic()
            if valid:
                if reuse and prefix_state is None:
                    prefix = encoded[0][:group['prefix']]
                    prefix_state = (prefix, prefill(model, prefix))
                result = generate_batch(model, tokenizer, [encoded[i] for i in valid], prefix_state)
                if reuse and not check_path.exists():
                    reference = generate_batch(model, tokenizer, [encoded[i] for i in valid])
                    reuse = result.token_ids == reference.token_ids
                    check = dict(match=reuse, prompt_hashes=block, prefix_tokens=group['prefix'])
                    tmp = check_path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(check))
                    tmp.replace(check_path)
                    if not reuse:
                        prefix_state = None
                        result = reference
                for i, tokens in zip(valid, result.token_ids, strict=True):
                    results[i] = dict(text=tokenizer.decode(tokens, skip_special_tokens=True),
                                      input_tokens=len(encoded[i]), output_tokens_excluding_stop=len(tokens))
            seconds = time.monotonic() - before
            for key, path, answer in zip(block, targets, results, strict=True):
                if path.exists():
                    continue
                record = dict(user_id=indexed[key]['user_id'], prompt_sha256=key, response=answer,
                              batch_first_key=block[0], batch_seconds=seconds, prefix_tokens=group['prefix'] if reuse else 0)
                temp = path.with_suffix('.tmp')
                temp.write_text(json.dumps(record) + '\n')
                temp.replace(path)
                done += 1
            print(json.dumps(dict(processed=done, batch_seconds=round(seconds,2), prefix_tokens=group['prefix'] if reuse else 0,
                                  peak_GB=round(mx.get_peak_memory()/1e9,2))), flush=True)
            mx.clear_cache()
    assert done == len(keys)


class Replay:
    def __init__(self, *args):
        self.metadata = json.loads((OUT / 'settings.json').read_text())
        plan = OUT / 'prefix_plan.json'
        if plan.exists():
            self.metadata.update(prefix_reuse_tokens=4096, prefix_plan_sha256=digest(plan.read_text()))

    def generate(self, prompt, max_new_tokens):
        assert max_new_tokens == 512
        answer = json.loads((OUT / 'responses' / (digest(prompt) + '.json')).read_text())['response']
        if 'invalid' in answer:
            raise ValueError(answer['invalid'])
        return answer


def replay():
    with patch.object(runtime, 'LocalGenerator', Replay):
        ranker.main(['--data-dir', str(TEAM / 'data/FAR-Trans'), '--output-dir', str(OUT / 'course'),
                     '--users-file', str(PACKAGE / 'users.txt'), '--cutoff','2021-09-01',
                     '--horizon-days','60','--candidate-count','50','--model',MODEL_ID,
                     '--revision', REV,'--on-invalid','fallback'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--first', type=int, help='Generate the first N unique prompts in standard batches')
    parser.add_argument('--reuse-prefix', action='store_true')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.replay:
        replay()
    else:
        generate(BATCH if args.pilot else args.first, args.reuse_prefix)
