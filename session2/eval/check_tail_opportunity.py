#!/usr/bin/env python3
# Generated with an AI assistant.
"""Measure the best possible gain from reranking only the unfixed slots on development data."""
import json
import sys
from pathlib import Path
from statistics import mean

from verify_metrics import ground_truth, rows as csv_rows

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "session3" / "eval"))
from verify_june import json_lines, score


def check(directory, replay):
    rows = json_lines(directory / "frozen_inputs.jsonl")
    eligible, ordered, truth = ground_truth(ROOT / "data/FAR-Trans", replay["cutoff"], replay["end_exclusive"])
    users = [r["user_id"] for r in rows]
    if users != ordered[:100]:
        raise ValueError("Unexpected development cohort")
    history = {}
    for r in rows:
        section = r["prompt"].split("\nFIXED_CANDIDATES_JSON:\n")[0].rsplit("\nPAST_HISTORY_JSON:\n", 1)[1]
        history[r["user_id"]] = [r["all_alias_to_id"][entry["asset_alias"]] for entry in json.loads(section)]
    # For long histories, the prompt is capped at 20. Recover full counts from the
    # transactions, even though only the first ten items can enter the prefix.
    counts = {u: set() for u in users}
    for t in csv_rows(ROOT / "data/FAR-Trans/transactions.csv"):
        u = t["customerID"]
        if (u in counts and t["ISIN"] in eligible and t["timestamp"][:10] < replay["cutoff"]
                and t["transactionType"] == "Buy" and int(t["transactionID"]) >= 0):
            counts[u].add(t["ISIN"])
    selected = set(sorted(users, key=lambda u: -len(counts[u]))[:20])
    result = []
    for r in rows:
        u = r["user_id"]
        prefix = history[u][:10]
        tail = [a for a in r["rrf_top10"] if a not in prefix]
        control = (prefix + tail)[:10]
        called = u in selected and len(prefix) < 10
        pool_tail = [a for a in r["pool_ids"] if a not in prefix]
        # Labels enter only this retrospective upper bound. Relevant tail items first
        # maximize binary DCG when the prefix and candidate pool are held fixed.
        ideal = (prefix + sorted(pool_tail, key=lambda a: a not in truth[u]))[:10] if called else control
        control_score = score(control, truth[u])["ndcg"]
        ceiling = score(ideal, truth[u])["ndcg"]
        if ceiling + 1e-12 < control_score:
            raise ValueError("The diagnostic ceiling is below the control")
        result.append((called, bool(truth[u]), bool(set(pool_tail) & truth[u]), control_score, ceiling))
    base = mean(v[3] for v in result)
    if abs(base - replay["metrics"]["recency_rrf"]["all"]) > 1e-12:
        raise ValueError("Control does not reproduce the frozen development result")
    calls = [r for r in result if r[0]]
    if len(calls) != replay["model_calls_needed"]:
        raise ValueError("Routing does not match the saved replay")
    return dict(users=len(users), routed_calls=len(calls), called_users_with_purchases=sum(v[1] for v in calls),
                called_users_with_relevant_unprotected_candidate=sum(v[2] for v in calls),
                called_users_with_room_to_beat_control=sum(v[4] > v[3] + 1e-12 for v in calls),
                matched_control=base, perfect_routed_tail=mean(v[4] for v in result),
                max_possible_gain_over_control=mean(v[4] - v[3] for v in result))


if __name__ == "__main__":
    windows = json.loads((ROOT / "results/recency_prefix_development.json").read_text())["windows"]
    out = ROOT / "session2/outputs"
    print(json.dumps({name: check(out / folder, windows[name])
                      for name, folder in (("april", "april_selective"), ("june", "june_a"))}, indent=2))
