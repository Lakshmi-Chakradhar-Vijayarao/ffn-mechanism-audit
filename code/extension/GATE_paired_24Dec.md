# Gate P: intervals for the headline spread comparison and paired detector-vs-ReDeEP increments

Written 24 Dec 2026, before any run. Reason: an independent review of the v2 draft found that the abstract's lead comparison (pooled spread 0.095 against within-task spread 0.238) has no interval, and that the contrast between ReDeEP (does not meet the criteria) and the other detectors is never tested as a difference.

## Data and procedure (nothing new is fitted beyond Gate X / Gate R3)
- Same 450 Llama-2-7B test responses, same 20 seeds × 5 stratified folds, same metadata model, same held-out ReDeEP score, same bootstrap (2,000 resamples of responses, seed 12345) as `extension/reanalysis_x.py` (Gate X).
- One run with all six detectors in one score file: TPA, LUMINA, RAGLens (Llama), from `extension/runs/readout_all/scores_x.json`, plus LettuceDetect and HHEM-2.1 from `decision-point/h1/results/ragtruth_finetuned_scores.json` (joined by source_id and model `llama-2-7b-chat`, as Gate R3 did). RAGLens (all generators) is carried along but is not one of the six.
- Script `extension/reanalysis_paired.py` = `reanalysis_x.py` with one change: every bootstrap draw is kept, and the readouts below are computed draw by draw (so all intervals are paired).

## Instrument check (STOP and report if it fails)
Each detector's point values for pooled, within, between and per-fold increment must equal the published values (p_x.json for ReDeEP, TPA, LUMINA, RAGLens; r3_P2_L.json for LettuceDetect, HHEM) within 0.001.

## Readouts (percentile 95% intervals over the 2,000 paired draws)
R1. Spread difference D = (max − min of within-task AUROC over the six) − (max − min of pooled AUROC over the six). Also the ratio of the two spreads.
R2. The same with ReDeEP excluded (five detectors).
R3. For each of the five other detectors, the paired difference in per-fold increment over metadata (detector − ReDeEP), and the paired difference in within-task AUROC (detector − ReDeEP). Holm adjustment across the five comparisons for each quantity: report Holm-adjusted two-sided bootstrap p-values (2 × min(share of draws ≤ 0, share ≥ 0)).

## Decision rules (fixed now)
- R1: if the interval of D excludes 0, the abstract keeps "compresses" and adds the interval. If it includes 0, the abstract and conclusion replace "compresses" with a descriptive statement of the two ranges plus the interval, and drop "2.5 times".
- R2: reported in the body next to R1 whatever it shows. If R2's interval includes 0, the text says the widening depends on ReDeEP.
- R3: for each detector whose Holm-adjusted p for the increment difference is ≥ 0.05, the text must say that detector's increment is not shown to differ from ReDeEP's. In particular, if LUMINA − ReDeEP is not significant, §3 must say that the criterion split between them is not itself a tested difference.
- No existing result or verdict is changed by this gate; it adds intervals and sentences only.
