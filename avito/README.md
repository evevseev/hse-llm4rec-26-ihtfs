# AVITO final run

The team froze the recommendation code at commit `083ba8c574871765e6f973bffacd2da94e6db9a9`. The inputs use the 1,000 users and the data checksums in the AVITO final package. The model was Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The MacBook Pro used an M3 Pro, FP16, greedy decoding and five users per worker.

## Run the team method

Use Python 3.13.18, PyTorch 2.11.0, Transformers 4.57.6 and LM Format Enforcer 0.11.3. Follow steps 1 and 2 of the [quickstart](../session2/QUICKSTART.md) for the course starter, the four FAR-Trans CSVs and the model snapshot. Install both sets of requirements. From the team repository root, set `PACKAGE` to the extracted AVITO package and `OUT` to an empty output directory.

```bash
uv pip install --python data/venv/bin/python -r session2/requirements.txt -r session3/requirements.txt
export PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
data/venv/bin/python session2/protocol_final.py prepare --protocol "$PACKAGE/protocol.json" --data-dir data/FAR-Trans --output-dir "$OUT"
data/venv/bin/python session2/protocol_final.py run --output-dir "$OUT" --device mps --block-size 5
data/venv/bin/python "$PACKAGE/avito_final_evaluate.py" --data-dir data/FAR-Trans --predictions "$OUT/predictions.csv"
```

The paper reports all-user nDCG@10 of 0.06724188855718924. The recent-purchase prefix with an RRF fill scored 0.06740904901215546. See the [official comparison](../results/avito_final.json) and [user-level check](verification.json). The submitted CSV has SHA-256 `6d5e7f8ce0196a16c37faebba948aaadb79a97033bbd85810e053a6d687cfb26`.

## Verify the submitted files on CPU

In the accompanying code ZIP, `avito/` contains the exact frozen inputs, raw answers, parser decisions, settings, run manifest and evaluator output. Join the three JSONL files on `user_id`. The 108 rows in `responses.jsonl` correspond to users who needed a model call. The other 892 users each have an input and a served-list log. The file names and commands for both course references are in the archive's top-level README.

```bash
python3 avito/verify.py --package "$PACKAGE" --data data/FAR-Trans --evidence "$EVIDENCE" --predictions "$PREDICTIONS"
```

This checks the file and prompt hashes, eligible assets, distinct ranks and identifiers, raw answers and serving decisions. It independently computes nDCG from the final and matched lists using the course loader's labels and identifies the user whose score changed.

## Supplied Ranker

The [complete evaluation](../results/avito_ranker_final.json) scored 0.034644058199752525 on 1,000 users. The original CBF order scored 0.03207602198859759. The course parser accepted 709 lists and served its fallback for 291 users. The final code archive includes the raw replies and the exact predictions.

For fresh MLX inference, copy the three [reference runner files](ranker/) into `final/preflight/` alongside the team clone, following the directory layout and commands in the submission archive's README. The team method and the supplied Ranker use separate models.
