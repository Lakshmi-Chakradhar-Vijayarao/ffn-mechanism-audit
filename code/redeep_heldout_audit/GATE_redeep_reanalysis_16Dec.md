# Gate R: re-analysis of existing ReDeEP scores (frozen 16 Dec 2026, before any run)

Scope: CPU only, on data already in hand: the released Llama-2-7B per-chunk scores (450 responses) and our Llama-2-13B per-chunk scores (450 responses, supp_v4_additions/results/redeep_13b/scores_13B.jsonl). No model runs, no new data, no new detectors. Script: supp_v4_additions/code/redeep_heldout_audit/reanalysis.py.

## Why
Strict reviews (16 Dec) raised two method problems with intervals already in the paper:
1. The 95% intervals averaged lower and upper endpoints over 20 seeds (the 7 Nov pre-registration's method). That is not a valid interval for the seed-averaged statistic.
2. In paired_ci.py, ReDeEP's held-out score comes from response-grouped folds while the metadata models use different row folds, so each metadata test fold mixes ReDeEP scores from several fitted rankers.
Reviewers also asked for an interval on the selection optimism, and for "most of the pooled AUROC separates tasks" to be measured rather than asserted.

## Common design
- 20 seeds. Per seed: one set of 5 response-level folds, stratified by response label (sklearn StratifiedKFold, shuffle, random_state = seed). Every model in a seed uses the same folds.
- ReDeEP per fold: ranking (audit.rank_features) and min-max scaling fitted on training-fold chunks; published counts and weights (7B: 3, 4, 0.6, 1; 13B: 9, 3, 1.8, 1). Response score = mean chunk score.
- Metadata: logistic regression (max_iter 5000) on task one-hot + log(1 + words) + number of chunks, fitted on training folds.
- Metadata + ReDeEP: same, plus the ReDeEP response score (training rows use the score from the training-fold ranking, i.e. in-sample within training; this can only favour the increment).
- Intervals: one global bootstrap of responses (2,000 resamples, seed 12345) shared by all seeds; in each resample the statistic is computed for every seed with that seed's fixed out-of-fold predictions and then averaged over seeds. Percentile 2.5–97.5. Model refitting is not bootstrapped (stated as a limitation).

## Readouts
- R1 paired, per-fold AUROC (mean over folds, then seeds): d1 = ReDeEP − metadata; d2 = (metadata + ReDeEP) − metadata.
- R2 selection optimism = in-sample AUROC (ranking and scaling on all responses, published counts) − held-out pooled AUROC (mean over seeds), with interval.
- R3 pair decomposition of response-level AUROC into between-task pairs (hallucinated and clean response from different tasks) and within-task pairs, with pair weights: for held-out ReDeEP, metadata, and random candidates (200 draws of head and layer orders at the published counts, scaling on all responses; mean and 2.5–97.5 range over draws, no bootstrap).
- R1–R3 for 7B; R1–R3 for 13B, described as our scores (13B R-fail).

## Decision rules (fixed now)
- R1 7B: if the d1 interval includes 0 and the d2 interval includes 0, the abstract keeps "indistinguishable / no detectable increment" and the new intervals replace the endpoint-averaged ones in the abstract and main text; the pre-registered intervals move to a footnote or appendix, labelled as such. If either new interval excludes 0, the abstract reports its direction and value instead.
- R1 13B: if the d1 interval excludes 0 in the same direction as the pre-registered H3 (upper bound < 0), the H3 sentence stands; if it includes 0, the H3 sentence adds "not robust to a shared-fold analysis".
- R2: the title and abstract may call selection optimism small only if its interval's upper bound is below 0.05. Otherwise "small" is removed.
- R3: the text may say "most of the pooled AUROC comes from separating tasks" only if between-task pairs carry more than half the pair weight and the held-out ReDeEP within-task AUROC interval contains the random-candidate within-task mean. Otherwise the sentence reports the numbers without "most".
- No other analysis is run under this gate. Whatever the outcome, it is reported.
