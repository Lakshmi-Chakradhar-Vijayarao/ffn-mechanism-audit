# Experiment gate: four CPU checks on released data (frozen 15 Dec 2026, 18:01 IST, before any run)

Data:
- ReDeEP release: `llama2_7B_response_chunk.json`, the only per-response scores shipped. The 13B and Llama-3-8B folders hold only hyperparameter and top-k files.
- RAGTruth `response.jsonl` + `source_info.jsonl`: labels for 6 models × 450 test responses.

No GPU and no new generations. Every check reuses `audit.py` (ranking, scoring, folds, AUROC, bootstrap) unchanged.

Common rules:
- 20 seeds × grouped 5-fold CV over responses unless stated.
- Bootstrap 95% CIs use 2,000 resamples.
- Decisions use CI half-widths, not point gaps.
- Data-to-text has 27 non-hallucinated responses out of 150, so its within-task numbers are reported but never drive a decision.

## P. Paired CI: held-out ReDeEP vs metadata model (Llama-2-7B)

- **Hypothesis:** the held-out detector is not distinguishable from the metadata model (task + log words + chunks), and its increment over it is small.
- **Why existing data cannot answer it:** only point estimates exist (0.739 vs 0.721/0.735; increment 0.0096).
- **Method:** same folds and seeds as `shortcut_perfold.py`. Paired bootstrap over responses, resampled within each test fold. Statistic = the per-fold mean AUROC difference.
  - (i) ReDeEP − metadata.
  - (ii) metadata+ReDeEP − metadata.
  - CIs averaged over seeds, as for `heldout_auc_ci_mean`.
- **Make:**
  - CI of (i) includes 0 → the abstract says "indistinguishable from a metadata-only model".
  - CI of (ii) excludes 0 → "small, non-zero increment". Includes 0 → "no detectable increment".
- **Kill:** none. Whichever way it goes, the result goes in the abstract.

## A. Task-only baselines on all six RAGTruth models (labels only)

- **Hypothesis:** the task imbalance is a property of the RAGTruth test set, not of Llama-2-7B. The data-to-text flag reaches AUROC ≥ 0.65 on most models.
- **Why existing data cannot answer it:** only Llama-2-7B has been decomposed.
- **Method:**
  - For each model: hallucination rate per task.
  - Closed-form AUROC of the data-to-text flag and of the task-rate score.
  - Per-fold CV AUROC of logistic(task + log words).
  - Bootstrap CI on the data-to-text flag.
  - A response counts as hallucinated if `labels` is non-empty.
  - Sanity gate: Llama-2-7B must give 0.712 ± 0.005 with RAGTruth labels. If not, stop and report the label mismatch.
- **Make:** lower CI bound of the data-to-text flag > 0.60 on ≥ 4/6 models → "any detector evaluated pooled on RAGTruth inherits a task-only baseline of X–Y". Add one row group to the paper.
- **Kill:** ≥ 3/6 models with CI including 0.60 → state that the confound is model-specific and keep the claim to Llama-2-7B.
- **Not claimed:** anything about ReDeEP on those models, which needs inference (a separate GPU gate).

## B. Cross-task transfer of the component ranking (Llama-2-7B)

- **Hypothesis:** if the ranked heads and layers track faithfulness, a ranking learned on one task transfers to another. If they track the task, the top sets differ by task and transfer fails.
- **Why existing data cannot answer it:** all rankings so far are pooled across tasks.
- **Method:**
  - For each source task s, rank the 32 heads and 32 layers on all chunks of s (published counts 3/4, k=0.6, scaler fit on s). Score each other task t. Report AUROC within t with a bootstrap CI.
  - Head-set overlap: Jaccard of the top-3 heads and the top-4 layers between tasks.
  - Reference for the overlap: split-half Jaccard within a task (200 random halves of the responses).
- **Make (task-specific):** cross-task Jaccard below the 2.5th percentile of the within-task split-half Jaccard for both QA and Summary, in either direction → "the selected components differ by task".
- **Make (transfer):** transfer AUROC CIs exclude 0.5 for both QA ↔ Summary directions → "partial transfer between the two non-structured tasks".
- **Kill:** neither make condition holds → report as inconclusive at n = 150 per task. No claim.

## C. Within-task ranking, nested (Llama-2-7B)

- **Hypothesis:** ranking inside one task does not recover clearly more within-task signal than the pooled ranking (held-out 0.41 / 0.58 / 0.63).
- **Why existing data cannot answer it:** components have only been ranked pooled.
- **Method:**
  - Within each task: 5-fold CV grouped by response and stratified by label, 20 seeds. Ranking and scaler fit on the training folds only.
  - (C1) published counts 3/4 and k = 0.6.
  - (C2) i, j, k re-chosen inside the training folds (`inner_select`), 5 seeds, descriptive.
  - Also in-sample within-task AUROC, so the within-task optimism is visible.
- **Make:** C1 mean exceeds the pooled-ranking within-task value by more than the half-width of its bootstrap CI, for QA or Summary → "task-specific ranking recovers signal that pooled ranking misses".
- **Kill:** otherwise → "little within-task signal to recover".

## Next action after the results

1. Write the numbers into `main.tex`:
   - P goes in the abstract and Step 5.
   - A goes in a short paragraph and table in the ReDeEP section.
   - B and C go in one paragraph plus a table in the ReDeEP section.
2. Changelog entry.
3. Scripts and JSON go to `supp_v4_additions`, for later push and Zenodo v4. There is no push without an explicit yes.

GPU re-run of ReDeEP on Llama-2-13B: considered only if A makes and B/C leave the question open. It gets a separate gate.
