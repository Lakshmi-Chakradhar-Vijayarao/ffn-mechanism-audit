# Gate RM: do the increments survive a richer metadata model? (27 Dec 2026) FROZEN before results.

Reviewer objection (STRICT_REVIEW_27Dec.md §c): a stronger metadata baseline could shrink every increment.
Data: extension/runs/gate_p/in_p.csv (450 responses; six detectors; task_type, log_words, n_chunks).

## Instrument (I0)
Cross-fitted increment = pooled AUROC of out-of-fold predictions from logistic(metadata + detector) minus logistic(metadata), 5-fold StratifiedKFold (task×label), 20 seeds, predictions averaged over seeds; detector standardised on training rows. With the paper's metadata model (task dummies + log_words + n_chunks, logistic C=1e6) it must reproduce the paper's refit increments (+0.042, +0.018, +0.092, +0.048, +0.093, +0.121 for LUMINA, ReDeEP, RAGLens, TPA, HHEM, LettuceDetect) within 0.015 each. If I0 fails, STOP and report.

## Richer metadata models (fixed, no tuning)
- M1: logistic with task dummies, log_words, n_chunks, and task×log_words, task×n_chunks interactions (C=1e6).
- M2: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0) on task code, log_words, n_chunks; increment model = same booster with the detector added.

## Inference
Paired bootstrap over responses (2,000, within task) of the increment computed from the fixed out-of-fold predictions.

## Decision (per detector, per model)
- ROBUST: the increment changes by ≤ 0.02 from I0's value AND whether its 95% interval excludes zero is unchanged.
- FRAGILE: otherwise.
Paper consequence: all ROBUST → one sentence + appendix row ("increments hold under two richer metadata models"). Any FRAGILE → report which, in the body next to Table 1, with numbers.
