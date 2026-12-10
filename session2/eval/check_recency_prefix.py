#!/usr/bin/env python3
# Generated with an AI assistant for a development sensitivity check.
"""Replay one registered recency-prefix rule on the April and June development logs."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from verify_metrics import ground_truth, rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "session3/eval"))
from verify_june import json_lines, parse, score


def evaluate(run, response_path):
    protocol = json.loads((run / "protocol.json").read_text())
    cutoff, end = protocol["label_window"]
    data = ROOT / "data/FAR-Trans"
    eligible, ordered, truth = ground_truth(data, cutoff, end)
    users = ordered[:100]
    inputs = json_lines(run / "frozen_inputs.jsonl")
    if [r["user_id"] for r in inputs] != users:
        raise ValueError("Unexpected development cohort")
    history = {u: {} for u in users}
    for r in rows(data / "transactions.csv"):
        u, asset, day = r["customerID"], r["ISIN"], r["timestamp"][:10]
        if (u in history and asset in eligible and day < cutoff and
                int(r["transactionID"]) >= 0 and r["transactionType"] == "Buy"):
            history[u][asset] = max(day, history[u].get(asset, ""))
    selected = set(sorted(users, key=lambda u: -len(history[u]))[:20])
    raw = json_lines(response_path)
    responses = {r["user_id"]: r for r in raw}
    if len(raw) != len(responses) or not selected <= responses.keys():
        raise ValueError("Missing or repeated responses for selected users")
    nonempty = [bool(truth[u]) for u in users]
    scores = defaultdict(list)
    counters = Counter()
    for source in inputs:
        u = source["user_id"]
        pool = set(source["pool_ids"])
        base = source["rrf_top10"]
        prefix = sorted(history[u], key=lambda asset: (-int(history[u][asset].replace("-", "")), asset))[:10]
        if not set(prefix) <= pool:
            raise ValueError("A protected asset is outside the frozen pool")
        text = source["prompt"].rsplit("\nFIXED_CANDIDATES_JSON:\n", 1)[0].rsplit("\nPAST_HISTORY_JSON:\n", 1)[1]
        visible = [source["all_alias_to_id"][r["asset_alias"]] for r in json.loads(text)][:10]
        if visible != prefix:
            raise ValueError("Prompt history and independently reconstructed recent buys differ")
        tail = base
        if u in selected:
            r = responses[u]
            if hashlib.sha256(source["prompt"].encode()).hexdigest() != r["prompt_sha256"]:
                raise ValueError("Prompt mismatch")
            tail, failure, _ = parse(r["raw_response"], source["alias_to_id"], base)
            if tail != r["ranked_ids"]:
                raise ValueError("Parser decision mismatch")
            if len(prefix) < 10:
                counters["model_calls_needed"] += 1
                counters["accepted_calls"] += failure is None
        protected = (prefix + [x for x in tail if x not in prefix])[:10]
        control = (prefix + [x for x in base if x not in prefix])[:10]
        counters["different_from_matched_control"] += protected != control
        counters["changed_users_with_purchases"] += bool(truth[u]) and protected != control
        for method, ranking in dict(rrf=base, latest_buy=source["baseline_rankings"]["latest_buy"],
                                    selective=tail, recency_rrf=control, recency_selective=protected).items():
            if len(set(ranking)) != 10 or len(ranking) != 10:
                raise ValueError("Invalid served list")
            scores[method].append(score(ranking, truth[u])["ndcg"])
    return {
        "cutoff": cutoff, "end_exclusive": end, "users": len(users), "with_buys": sum(nonempty),
        "gate_selected": len(selected), **counters,
        "metrics": {k: {"all": mean(v), "with_buys": mean(x for x, b in zip(v, nonempty) if b)}
                    for k, v in scores.items()},
        "source_protocol_hash": protocol["protocol_hash"],
        "raw_responses_sha256": hashlib.sha256(response_path.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    outputs = ROOT / "session2/outputs"
    april = outputs / "april_selective"
    tests = {
        "april": evaluate(april, april / "responses.jsonl"),
        "june": evaluate(outputs / "june_a", ROOT / "session3/outputs/june_a_json_constrained/responses.jsonl"),
    }
    diffs = [r["metrics"]["recency_selective"]["all"] - r["metrics"]["selective"]["all"] for r in tests.values()]
    print(json.dumps({"scope": "Development replay; no new model calls", "windows": tests,
                      "adopt_recency_prefix": min(diffs) >= 0 and max(diffs) > 0}, indent=2))
