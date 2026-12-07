# AVITO Final Project Feedback - IHTFS

Feedback on the reviewed draft or repository evidence, not a grade or defence decision.

**C1 - Distinguish format validity from ranking quality.** In the 100-user June run, all strict free-generation outputs used RRF fallback, so 0.03554 measures served RRF, not an effective LLM ranker. JSON-constrained generation produced 89/100 valid lists but scored 0.01349. Keep the served RRF ranking and the supplied Ranker as distinct references.

**C2 - Connect the logs to the final submission.** Link the exact inputs, raw outputs, parser decisions, served CSV and AVITO evaluator output. Reconcile the contributor names in the repository and registration with concrete evidence for each member. This feedback is based on repository evidence; the Project Feedback activity was optional.

## Final submission

Freeze your method on development data. Use the official AVITO 1,000-user package, report all-user nDCG@10 as primary, and label development and FKN scores separately. Report the four classical baselines and **both supplied LLM references: Encoder and Ranker**. The only performance target is to beat the supplied LLM Encoder on unrounded all-user nDCG@10. You do not need to beat the Ranker, Latest Buy, or Latest Buy or Sell. If your method falls short of the Encoder, report the shortfall. Also include the matched control for your claim. Link the exact commit, settings, submitted CSV and evaluator output. In Credit, link evidence of each member's completed contribution.
