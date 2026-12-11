# IHTFS - FAR-Trans Recommendation Project

HSE coursework (2026), LLM4Rec: AI-Assisted Recommender Systems.

## Team

- Roman Dmitrievich Zenin
- Evgeny Vasilyevich Evseev
- Valentina Aleksandrovna Plastinina

Roman tested Qwen's choice of purchase-history decay against a fixed rule on 100 June users and compared repeat-purchase rankings on 500 July users. [June evidence](https://github.com/rozepo/RecSys-LLMs/blob/db99b1af4243fe738ba6badb9b504f503c611ba2/project/roman-hw3/summary.json) and [July evidence](https://github.com/rozepo/RecSys-LLMs/blob/db99b1af4243fe738ba6badb9b504f503c611ba2/project/roman-hw3/repeat_summary.json).

Evgeny chose the fixed-pool comparison, requested the prompt-order control and tested constrained decoding with a coding assistant. [June verification](session3/eval/verify_june.py) and [official AVITO results](results/avito_final.json).

Valentina compared strict and robust parsing on the June development cohort and checked nDCG@10 by hand for one user. [Session 3 code and results](https://github.com/PlastininaVA/hse-llm4rec-26-ihtfs/tree/84090fc604810049bcc14b386091d1e8423b949d/session3).

## Research question

Can a frozen open-weight LLM improve nDCG@10 over reciprocal rank fusion (RRF)
when both rank the same candidate pool built from past purchases, content
similarity, and popularity on FAR-Trans?

The first planned comparison uses the starter's 100-user teaching cohort.
The final AVITO comparison uses the supplied 1,000-user list and the September 2021 cutoff. The output is a top-10 asset
list; accuracy against future purchases does not measure investment suitability
or profit.

## Final submission

The [AVITO reproduction instructions](avito/README.md) link the frozen code, evaluator result and user-level verification.

## Development history

Session 2 implements a frozen 50-candidate pool, RRF, and the Qwen reranker.
June A/B were run on 100 users each. Strict JSON validation rejected every
fenced model response, so Qwen used the RRF fallback throughout; no improvement
is claimed. Aggregate metrics and protocol settings are in `results/`.

For a fresh clone, see the [Session 2 quickstart](session2/QUICKSTART.md). The
June reproduction path is PyTorch-only and does not require MLX.

Session 3 compares the saved June A run with a new JSON-constrained run on the
same ordered candidate lists. See the [Session 3 quickstart](session3/README.md),
[aggregate comparison](results/session3_summary.json),
[independent checks](results/session3_independent_checks.json), and
[provided Ranker reference check](results/session3_course_ranker.json).

## Materials

- [Study plan and related work](session1/session1_plan_and_literature.md)
- [Candidate-pool and RRF protocol](session1/session1_candidate_protocol.md)
- [Review clarifications and input contract](session1/audit_addendum.md)
- [Proposed English reranking prompt](session1/prompts/rerank.txt)
- [Actual released record and provenance](session1/session1_data_example.md)
- [Independent source check](session1/eval/verify_evidence.py)
- [Saved verification output](session1/results/independent_verification.json)
- [Reproducibility check](session1/results/reproducibility_check.json)
- [Analytical design checks](session1/results/design_checks.json)
- [Session 2 quickstart](session2/QUICKSTART.md)
- [Session 2 aggregate metrics and checks](results/session2_summary.json)

To repeat the source check, download the official data separately and run:

```bash
python3 session1/eval/verify_evidence.py \
  --data-dir /path/to/FAR-Trans \
  --output /tmp/far-trans-verification.json
```

The script uses only the Python standard library. Raw data, private reports,
AI session exports, and course materials are not stored in this repository.
AI assistance and the boundaries of verification are described in the individual
submission.

## Sources

- [FAR-Trans dataset](https://researchdata.gla.ac.uk/1658/), University of Glasgow,
  CC BY 4.0.
- J. Sanz-Cruzado, N. Droukas, and R. McCreadie,
  [FAR-Trans: An Investment Dataset for Financial Asset Recommendation](https://arxiv.org/abs/2407.08692), 2024.
- [Course starter](https://github.com/dryjins/RecSys-LLMs/tree/51337032503c56e3a28ef646a24aa016782e1bd3/project/far-trans).

Initial Session 1 artifacts are also preserved in
[Evgeny's individual coursework repository](https://github.com/evevseev/hse-llm4rec-26/tree/main/week7).
