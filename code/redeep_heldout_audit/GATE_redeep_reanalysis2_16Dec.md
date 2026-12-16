# Gate R2: addendum to Gate R (frozen 16 Dec 2026, before any run)

Scope: CPU only, same data as Gate R (released Llama-2-7B per-chunk scores; our Llama-2-13B scores). No model runs. Scripts: supp_v4_additions/code/redeep_heldout_audit/reanalysis2.py, plus the public tool baseline-increment 0.13.0 (PyPI) run from its command line.

## Why
A second strict review (16 Dec) raised:
1. The paper reports no refit-based test of the increment, and the author's own record holds an earlier refit-permutation result on the 7B data (+0.014 [0.007, 0.041], p = 0.005; baseline-increment tool, 10 seeds, pooled metadata baseline, Nov 2026) that the paper did not report.
2. The paired comparison is reported only with AUROC computed within folds; with pooled out-of-fold AUROC the detector leads metadata (0.739 vs 0.721 in the pre-registered run).
3. "Within a task, no better than random" rests on point estimates with no percentile.

## Readouts
- T1 (refit-based increment). Input: for each response, the held-out ReDeEP score averaged over the 20 seeds of Gate R's shared stratified folds (each seed's score comes from a ranking not fitted on that response), plus task type, log word count and chunk count. Run `baseline-increment` 0.13.0 with --score redeep_heldout_score --label hallucinated --group response --baselines task_type,log_words,n_chunks --strata task_type --perm-strata task_type, all other options at their defaults. Record its increment, interval, permutation p and verdict. For 7B and 13B.
- T2 (pooled paired comparison). On Gate R's shared folds, d1 and d2 with AUROC computed on pooled out-of-fold predictions (per seed, then averaged), with the same shared bootstrap as Gate R.
- T3 (percentiles). For each task, the percentile of the held-out detector's within-task AUROC (20-seed mean, as in the paper) among the 200 random draws of within_task_random.py (same seed and code), and the share of draws at or above it. For the pooled within-task-pair AUROC, the same against Gate R's 200 random draws.

## Decision rules (fixed now)
- T1: if the tool's verdict is SUPPORTED (increment ≥ its minimum, interval lower bound > 0, permutation p < 0.05) for 7B, the abstract, title and conclusion say the detector adds a small but detectable increment over metadata and give its size; "no detectable increment" is removed everywhere. Otherwise the paper keeps "no detectable increment", reports the tool's result in the text, and discloses the earlier November result and why it differs (pooled metadata baseline, 10 seeds, different folds).
- T2: reported next to the per-fold comparison in Section 4 and Appendix B. If the pooled d1 interval excludes 0 while the per-fold one does not, the abstract must say the comparison depends on the AUROC computation.
- T3: if the detector's within-task AUROC is above the 97.5th percentile of random draws in any task other than data-to-text, "level with random components" is removed for that task. Otherwise reported as percentiles.
- Whatever the outcome, it is reported. No other analysis under this gate.
