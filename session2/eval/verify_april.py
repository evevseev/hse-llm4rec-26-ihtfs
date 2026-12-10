#!/usr/bin/env python3
# Generated with an AI assistant for an independent development check.
"""Rebuild April routing and served predictions, then score the CSV from raw data."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

from verify_metrics import ground_truth, rows, verify

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "session3" / "eval"))
from verify_june import json_lines, parse, score


def check(data, run):
    comparison = json.loads((run / "comparison.json").read_text())
    inputs = json_lines(run / "frozen_inputs.jsonl")
    log = json_lines(run / "responses.jsonl")
    served_rows = comparison["per_user"]
    eligible, ordered, truth = ground_truth(data, "2021-04-01", "2021-05-01")
    cohort = ordered[:100]
    if [r["user_id"] for r in inputs] != cohort or [r["user_id"] for r in served_rows] != cohort:
        raise ValueError("April users differ from the independently reconstructed cohort")
    history = {u: set() for u in cohort}
    for r in rows(data / "transactions.csv"):
        if (r["customerID"] in history and r["transactionType"] == "Buy" and
                int(r["transactionID"]) >= 0 and r["timestamp"][:10] < "2021-04-01"
                and r["ISIN"] in eligible):
            history[r["customerID"]].add(r["ISIN"])
    selected = set(sorted(cohort, key=lambda u: -len(history[u]))[:20])
    responses = {r["user_id"]: r for r in log}
    if set(responses) != selected or len(log) != 20:
        raise ValueError("Calls do not match the pre-cutoff selection")
    path = run / "selective_predictions.csv"
    selected_cases = []
    baseline_scores = []
    order_scores = []
    changed = 0
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for index, (frozen, served) in enumerate(zip(inputs, served_rows, strict=True), 1):
            u = frozen["user_id"]
            ranking = frozen["rrf_top10"]
            base_score = score(ranking, truth[u])["ndcg"]
            baseline_scores.append(base_score)
            pool = frozen["alias_to_id"]
            candidates = json.loads(frozen["prompt"].rsplit("\nFIXED_CANDIDATES_JSON:\n", 1)[1])
            initial = [pool[c["candidate_alias"]] for c in candidates]
            if len(initial) != 50 or set(initial) != set(pool.values()):
                raise ValueError("Candidate order does not cover the frozen pool")
            order_scores.append(score(initial[:10], truth[u])["ndcg"])
            if served["selected_for_qwen"] != (u in selected):
                raise ValueError("Served routing differs from independent history check")
            if u in selected:
                r = responses[u]
                digest = hashlib.sha256(frozen["prompt"].encode()).hexdigest()
                if digest != r["prompt_sha256"] or digest != frozen["prompt_sha256"]:
                    raise ValueError("Prompt hash mismatch")
                ranking, reason, _ = parse(r["raw_response"], pool, ranking)
                if (ranking != r["ranked_ids"] or bool(reason) != r["used_rrf_fallback"] or
                        (r["raw_response"] is not None and reason != r["failure_reason"])):
                    raise ValueError("Raw reply and logged decision disagree")
                selected_cases.append({
                    "position": index, "relevant_count": len(truth[u]), "fallback": bool(reason),
                    "rrf": base_score, "selective": score(ranking, truth[u])["ndcg"],
                })
            if ranking != served["selective_top10"] or frozen["rrf_top10"] != served["rrf_top10"]:
                raise ValueError("Reconstructed and saved predictions differ")
            changed += ranking != frozen["rrf_top10"]
            writer.writerows(("qwen_top20_history", u, rank, asset)
                             for rank, asset in enumerate(ranking, 1))
    checked = verify(data, path, "2021-04-01", 30, 100)["methods"]["qwen_top20_history"]
    reported = comparison["metrics"]["qwen_top20_history"]
    for field in ("ndcg_at_10", "ndcg_at_10_nonempty"):
        if not math.isclose(checked[field], reported[field], abs_tol=1e-14):
            raise ValueError("CSV score differs from the reported value")
    if not math.isclose(mean(baseline_scores), comparison["metrics"]["rrf"]["ndcg_at_10"], abs_tol=1e-14):
        raise ValueError("RRF score mismatch")
    return {
        "scope": "April development", "cohort": len(cohort), "calls": len(log),
        "eligible_assets": len(eligible), "selected_users_with_buys": sum(bool(truth[u]) for u in selected),
        "served_lists_different_from_rrf": changed, "valid_replies": sum(not x["fallback"] for x in selected_cases),
        "selective_csv_score": checked, "rrf_all": mean(baseline_scores), "initial_order_all": mean(order_scores),
        "selected_cases_with_purchases": [x for x in selected_cases if x["relevant_count"]],
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (run / "protocol.json", run / "frozen_inputs.jsonl", run / "responses.jsonl", path)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/FAR-Trans")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "session2/outputs/april_selective")
    args = parser.parse_args()
    print(json.dumps(check(args.data_dir, args.run_dir), indent=2))
