# Generated with an AI assistant. Reuse an exact token prefix within an MLX batch.
from collections import defaultdict

PREFIX = 4096


def batches(sequences, minimum=8):
    shared = defaultdict(list)
    for i, ids in enumerate(sequences):
        if PREFIX < len(ids) <= 8192 - 512:
            shared[tuple(ids[:PREFIX])].append(i)
    hot = [indices[:len(indices) // 4 * 4] for indices in shared.values() if len(indices) >= minimum]
    used = {i for group in hot for i in group}
    return hot, [i for i in range(len(sequences)) if i not in used]


def prefill(model, prefix):
    from mlx_lm.generate import BatchGenerator
    generator = BatchGenerator(model, prefill_step_size=512, prefill_batch_size=4, completion_batch_size=4)
    try:
        # Match the four-user prefill kernel. The last token is never evaluated.
        uids = generator.insert_segments([[prefix, [0]] for _ in range(4)], max_tokens=[1] * 4)
        for _ in range(len(prefix) // 512):
            progress, generated = generator.next()
            assert len(progress) == 4 and not generated
        assert all(r.progress[0] == len(prefix) for r in progress)
        return generator.extract_cache([uids[0]])[uids[0]][0]
    finally:
        generator.close()


def generate_batch(model, tok, inputs, prefix_cache=None):
    from mlx_lm.generate import batch_generate
    if prefix_cache is None:
        prompts = inputs
        caches = None
    else:
        prefix, cache = prefix_cache
        assert all(ids[:len(prefix)] == prefix and len(ids) > len(prefix) for ids in inputs)
        prompts = [ids[len(prefix):] for ids in inputs]
        # BatchGenerator merges the read-only per-layer entries into its own batch cache.
        caches = [cache] * len(inputs)
    return batch_generate(model, tok, prompts, prompt_caches=caches, max_tokens=512,
                          prefill_step_size=512, prefill_batch_size=len(inputs),
                          completion_batch_size=len(inputs), return_token_ids=True)
