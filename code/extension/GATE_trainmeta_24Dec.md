# Gate M: metadata model fitted on the training split (sensitivity check)

Written 24 Dec 2026, before any run. Reason: an independent review noted that the metadata model is fitted inside cross-validation on about 360 of the 450 test responses, while LettuceDetect, TPA and RAGLens (Llama) are trained on the 2,515 Llama-2-7B RAGTruth training responses. A stronger metadata model could lower every increment.

## Procedure
- Metadata features: task type (one-hot, from source_info.jsonl) and log1p of the response word count. Chunk count is ReDeEP's own chunking and does not exist for training responses, so it is dropped here (task + length; the paper reports this variant at 0.741 per fold in Table `tab:allmodels`).
- Fit: logistic regression (max_iter 5000) on the 2,515 Llama-2-7B training responses (label = any span label). Score m on the 450 test responses; nothing is fitted on test responses for m.
- Instrument check (STOP if it fails): the word count computed from response text (whitespace split) must equal the released `words` field on at least 99% of the 450 test responses; otherwise use the text-based count for both splits and say so.
- Increment of detector s over m: in each of the 20 seeds × 5 stratified folds of Gate X, fit logistic regression on [m, s] on the training folds and predict the test fold; per-fold AUROC(stacked) − AUROC(m), averaged over folds and seeds. ReDeEP's score is its held-out score (in_p.csv column, mean over seeds, as the tool input). Bootstrap over responses, 2,000 resamples, seed 12345, models held fixed (as in the paper).
- Readouts: pooled AUROC of m; per detector, the increment over m with its interval, beside the paper's per-fold increment over the CV metadata model.

## Decision rules (fixed now)
- If, for every detector, whether the interval excludes 0 is the same as under the paper's per-fold increment, add one sentence and a table row in Appendix D, and one clause in §3.
- If any detector's status changes, §3 reports it next to the main result and names the detector; the abstract's increment range is then given under both baselines.
- No existing result is changed or removed.
