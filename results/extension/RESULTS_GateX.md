# Gate X results (frozen gate: ../../GATE_extension_detectors_20Dec.md; amendments A1-A4 made before any readout)

## TPA (20 Dec 2026)

**Instrument check: PASS.**
- Mean AUROC over 5 seeds is 0.7875 (sd 0.0021). Published: 0.7873. Tolerance ±0.02.
- Per-seed AUROC: 0.7874, 0.7862, 0.7852, 0.7882, 0.7906.
- Best hyperparameters (50-trial Optuna on the train split): learning_rate 0.01, max_depth 7, subsample 0.6, colsample_bytree 0.9, gamma 0.2, reg_alpha 0.01, reg_lambda 2.

**Readouts (n = 450, 226 positive).** Harness: reanalysis_x.py P (20 seeds, bootstrap 2,000, rng 12345). Tool: baseline-increment 0.13.0 with the Gate R2 command.

| Readout | Point | 95% CI |
|---|---|---|
| P1 tool increment (spline headline) | +0.048 | [+0.020, +0.075], perm p = 0.005 → PASS |
| P2 pooled AUROC | 0.788 | [0.745, 0.829] |
| metadata pooled | 0.726 | [0.678, 0.773] |
| d1 pooled (TPA − metadata) | +0.062 | [+0.028, +0.098] |
| d2 pooled (metadata + TPA − metadata) | +0.047 | [+0.026, +0.070] |
| d1 per-fold | +0.052 | [+0.018, +0.088] |
| d2 per-fold | +0.044 | [+0.023, +0.067] |
| between-task pair AUROC | 0.832 | [0.787, 0.873] |
| **within-task pair AUROC** | **0.666** | **[0.613, 0.721]** |
| L: within-task after log-words residualisation | 0.642 | [0.589, 0.702] |
| per task: QA | 0.700 | [0.605, 0.792] |
| per task: Summary | 0.659 | [0.565, 0.745] |
| per task: Data2txt | 0.624 | [0.518, 0.733] |

On the same folds, ReDeEP (held out) scores 0.554 within tasks [0.495, 0.612], and 0.571 [0.509, 0.632] after length residualisation.

**Verdict under §4: PASS.** Tool lower bound > 0; pooled d2 excludes 0; within-task lower bound > 0.5.

**Caveat (scope).** TPA's per-token features are the authors' released files, not recomputed here.

**Files:** runs/tpa/{tpa_scores_7b.json, run_tpa.log, ragtruth_results.csv}; runs/readout_tpa/{p_x.json, in_x.csv, tool_tpa.txt, tool_tpa.json}.

## LUMINA (20 Dec 2026)

**Instrument check: PASS.**
- AUROC on the 450 is 0.7650. Published: 0.7646 (Table 2, Llama2-7B RAGTruth). Tolerance ±0.02.
- All 450 scores are finite. Runtime 1.87 s/response on 2xT4; max memory 11.3 / 10.4 GB.
- Kernel v2 (fp16 weights, fp32 lm_head and embedding outputs; amendment A1).
- The kernel ended with an error after all 450 scores were written: a numpy bool in the summary JSON. Only the summary file was affected, so the AUROC was recomputed locally from lumina_scores_7b.jsonl.
- Components alone: MMD (negated) 0.724; IPR 0.727.

**Readouts (same harness and tool).** Adding LUMINA left every TPA readout byte-identical.

| Readout | Point | 95% CI |
|---|---|---|
| P1 tool increment (spline headline) | +0.042 | [+0.016, +0.069], perm p = 0.005 → PASS |
| P2 pooled AUROC | 0.765 | [0.721, 0.806] |
| d1 pooled (LUMINA − metadata) | +0.039 | [−0.005, +0.083] |
| d2 pooled (metadata + LUMINA − metadata) | +0.013 | [+0.007, +0.020] |
| d1 per-fold | +0.030 | [−0.015, +0.075] |
| d2 per-fold | +0.014 | [+0.007, +0.022] |
| between-task pair AUROC | 0.812 | [0.768, 0.852] |
| **within-task pair AUROC** | **0.635** | **[0.574, 0.691]** |
| L: within-task after length residualisation | 0.640 | [0.581, 0.697] |
| per task: QA | 0.637 | [0.543, 0.726] |
| per task: Summary | 0.678 | [0.587, 0.765] |
| per task: Data2txt | 0.566 | [0.450, 0.677] |

**Verdict under §4: PASS.**
- Tool lower bound > 0; pooled d2 excludes 0; within-task lower bound > 0.5.
- On its own, LUMINA does not beat metadata (d1 includes 0). Added to metadata, it helps by +0.013.

**Files:** runs/lumina/{lumina_scores_7b.jsonl, lumina_items.json, lumina-l2-7b-ragtruth.log}; runs/readout_tpa_lumina/.

## RAGLens (in progress, 20 Dec 2026)

**Encode part A: COMPLETE.**
- 5,215 items: all 2,700 test + Llama-2-7B's 2,515 train. bf16, 2xT4, 125 min.
- Pilot: equivalence with RAGLens's encode_outputs max |diff| 0.0; truncation check 0.0.

**Encode part B:** running (12,575 train items; about 5 h projected).

**S_llama (primary audit score):**
- Fit on Llama-2-7B's 2,515 train responses, MI top-1000 + EBM, 2.2 min.
- AUROC on the 450 = 0.8310; on all 2,700 test = 0.8107.
- Table 1 reports 0.8413 for Llama2-7B; the gap is −0.010. Reported only: it supports the reading that Table 1 is the model's own responses, not a pass condition.
- Metadata readouts wait for the §9 instrument checks (S_all vs 0.8806; S_task diagonals), which need part B.

**R control:** 4 CPU kernels with 50 random sets each, running.

## RAGLens R control (random-feature sets) — completed 20 Dec 23:5x IST
Source: raglens/r_control_llama.json (r_control.py; S_llama from raglens_fit_llama.json; 200 random 1,000-feature sets, rng 1000+r, part A features, same EBM fit).
- Within-task pair AUROC on the 450 (point): S_llama 0.752.
- Random sets: median 0.692, 97.5th pct 0.730, max 0.740 (n = 200).
- S_llama exceeds all 200 random sets (percentile 100; share at or above = 0.0) -> beyond random: YES.
- Note: random SAE sets alone already reach ~0.69 within task, so most of the within-task signal comes from SAE features in general; MI selection adds ~+0.06 over the random median.

## RAGLens — final (21 Dec 07:5x IST)
Instrument checks (raglens/raglens_fit_main.json; frozen rule ±0.02; targets from RAGLens paper Table 2 / per-task table):
- S_all on all 2,700 test: 0.8908 vs 0.8806 (+0.010) PASS
- S_task own task (all generators): Summary 0.8377 vs 0.8191 (+0.019) PASS (near edge); QA 0.8889 vs 0.8835 (+0.005) PASS; Data2txt 0.8441 vs 0.8454 (−0.001) PASS
- Reported only: S_llama on the 450 = 0.8310 vs Table 1 0.8413 (−0.010).

Readout (runs/readout_all; TPA and LUMINA values unchanged from earlier runs):
| | S_llama (primary) | S_all (secondary) |
|---|---|---|
| Tool increment (spline headline) | +0.092 [+0.059, +0.124] PASS | +0.113 [+0.076, +0.149] PASS |
| Pooled AUROC (450) | 0.831 | 0.845 |
| d2 pooled | +0.088 [+0.060, +0.117] | +0.114 [+0.080, +0.148] |
| Between-task pair AUROC | 0.860 | 0.864 |
| Within-task pair AUROC | 0.752 [0.701, 0.801] | 0.792 [0.746, 0.834] |
| Length-residualised within | 0.732 [0.680, 0.785] | 0.762 [0.709, 0.810] |
| QA / Summary / Data2txt | 0.723 / 0.746 / 0.805 | 0.769 / 0.819 / 0.788 |
R control: beyond random (S_llama 0.752 > all 200 random sets; random median 0.692).
VERDICT (S_llama, frozen pass rule): PASS.

## Gate X summary (all three detectors PASS)
| Detector | Tool increment | Within-task pair AUROC | Length-resid within |
|---|---|---|---|
| ReDeEP (reference, same folds) | — | 0.554 [0.495, 0.612] | 0.571 |
| LUMINA | +0.042 [+0.016, +0.069] | 0.635 [0.574, 0.691] | 0.640 |
| TPA | +0.048 [+0.020, +0.075] | 0.666 [0.613, 0.721] | 0.642 |
| RAGLens S_llama | +0.092 [+0.059, +0.124] | 0.752 [0.701, 0.801] | 0.732 |
Reading: unlike ReDeEP, all three newer detectors carry signal beyond task/length/chunk metadata and rank within task above chance. Between-task pair AUROC still exceeds within-task for every detector (0.81–0.86 vs 0.64–0.75), so part of each pooled score still comes from task composition.
