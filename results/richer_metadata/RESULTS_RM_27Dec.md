# Gate RM result (27 Dec 2026): STOPPED at I0 (instrument check failed)

Frozen rule: if I0 fails, STOP and report. I0 required the script's increment with the paper's metadata model to reproduce the paper's refit increments within 0.015.
Ours vs paper: LUMINA 0.042/0.042, ReDeEP 0.010/0.018, RAGLens 0.089/0.092, TPA 0.051/0.048, HHEM 0.080/0.093, LettuceDetect 0.106/0.121 → exact differences 0.0004, 0.0076, 0.0029, 0.0028, 0.0129, 0.0152; LettuceDetect misses the 0.015 bound → FAIL.
Reason: this script is not the paper's instrument (the paper's refit increment comes from baseline-increment 0.13.0 with its own transforms, folds and seeds).

Descriptive only (not a verdict; instrument unvalidated):
- Paper metadata AUROC (this script) 0.737; M1 (interactions) 0.724; M2 (boosted trees) 0.724 — the richer models do not fit task metadata better out of fold.
- Increments under M1: 0.056 / 0.031 / 0.099 / 0.061 / 0.098 / 0.114 (LUMINA, ReDeEP, RAGLens, TPA, HHEM, LettuceDetect).
- Under M2: 0.036 / −0.012 / 0.088 / 0.039 / 0.090 / 0.127.
- Five detectors stay clearly positive under both; ReDeEP's increment is unstable around zero (as in the paper).

Next (needs a gate amendment, not run): repeat with the paper's own tool, adding the M1 interaction columns as baselines, so I0 holds by construction. Nothing goes into Paper D from this gate.

## Amended run (Amendments 1–2; paper's tool baseline-increment 0.13.0) — 27 Dec
I0' PASS: with the paper's baselines the tool reproduces every refit increment exactly (+0.042, +0.018, +0.092, +0.048, +0.093, +0.121).
Note: the tool already fits linear, spline and boosted-tree (gbm) baseline families and reports the increment over the best baselines-only family (spline in all six), so M2'/M3' are part of the paper's existing instrument.
M1' (task×log_words and task×n_chunks interactions added; headline family becomes linear, baselines 0.728):
| detector | paper | M1' | change | 95% CI M1' | verdict |
|---|---|---|---|---|---|
| LUMINA | +0.042 [0.016, 0.069] | +0.051 | +0.009 | [0.021, 0.082] | ROBUST |
| ReDeEP | +0.018 [−0.000, 0.035] | +0.027 | +0.009 | [0.004, 0.051] | FRAGILE (interval now excludes zero) |
| RAGLens | +0.092 [0.059, 0.124] | +0.098 | +0.006 | [0.063, 0.133] | ROBUST |
| TPA | +0.048 [0.020, 0.075] | +0.057 | +0.009 | [0.027, 0.087] | ROBUST |
| HHEM-2.1 | +0.093 [0.057, 0.128] | +0.093 | 0.000 | [0.056, 0.130] | ROBUST |
| LettuceDetect | +0.121 [0.082, 0.159] | +0.125 | +0.004 | [0.085, 0.164] | ROBUST |
gbm-family increments (paper baselines): ReDeEP −0.012; others +0.027 to +0.120.
Reading: a richer metadata model does not shrink the increments (all rise or stay); ReDeEP's verdict depends on the metadata model (−0.012 gbm, +0.018 spline, +0.027 with interactions). Frozen consequence: report next to Table 1.
