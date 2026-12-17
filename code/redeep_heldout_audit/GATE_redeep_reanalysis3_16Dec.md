# Gate R3: positive control, power, length control (frozen 16 Dec 2026, before any run)

Scope: CPU only. No model runs. Data:
- the released Llama-2-7B per-chunk ReDeEP scores (the same 450 test responses as Gates R and R2);
- the Gate R2 input file in7.csv (held-out ReDeEP score averaged over 20 seeds, label, task type, log1p word count and chunk count, all from the ReDeEP release);
- existing per-response scores for two fine-tuned detectors on all 2,700 RAGTruth test responses (decision-point/h1/results/ragtruth_finetuned_scores.json, scored 11 Nov 2026):
  - LettuceDetect: KRLabsOrg/lettucedect-base-modernbert-en-v1 @bbd77832, max token hallucination probability;
  - HHEM-2.1: vectara/hallucination_evaluation_model @de9a5e6b, 1 − consistency.

Join (checked before freezing; no detector AUROC computed on this set): for each of ReDeEP's 450 responses, its source_id is matched to the RAGTruth test response from llama-2-7b-chat for that source. 450/450 match, and the RAGTruth labels agree with ReDeEP's response labels 450/450.

Script: supp_v4_additions/code/redeep_heldout_audit/reanalysis3.py. Tool: baseline-increment 0.13.0 (PyPI).

## Why
A strict review of the locked paper (16 Dec) raised three objections:
1. The audit is never shown to pass any detector, so a reader can't tell a weak detector from a test that fails everything.
2. "Inconclusive" at n = 450 says nothing without the test's power.
3. The within-task result is not checked against response length.

## Disclosures
- The November analysis of these two detectors is already known to us. It averaged six generators per cell, used a difficulty baseline rather than this metadata model, and had no length control. There, the same-source pair AUROC was 0.72 (LettuceDetect) and 0.60 (HHEM), and the increment over source difficulty was +0.13 and +0.09. We expect LettuceDetect to pass here.
- LettuceDetect was trained on RAGTruth's training split, so it is in-distribution. HHEM's training data is not fully documented.
- These runs are therefore a **positive control for the audit**, not a fair comparison of detectors, and the paper will say so.
- The random-candidate percentile has no analogue for these detectors, which have no candidate pool. It is not applicable and is not replaced.

## Readouts

### P (positive control), for each of LettuceDetect and HHEM
Every step of Gates R and R2 is reused unchanged, except that the detector's out-of-fold score is its raw score: there is nothing to fit.
- P1: the tool, with the exact Gate R2 command and only --score changed (input = in7.csv plus the two score columns). Record the increment, interval, permutation p and primary verdict.
- P2: on Gate R's 20 shared StratifiedKFold seeds, with Gate R's shared bootstrap (rng 12345, 2000 resamples):
  - d1 (detector − metadata) and d2 (metadata + detector − metadata), per-fold and pooled;
  - between-task and within-task pair AUROC of the detector;
  - per-task AUROC.
- **Pass**, per detector, requires all three of:
  - the tool's increment interval lower bound > 0 (its primary verdict);
  - the pooled d2 interval excludes 0;
  - the within-task pair AUROC interval lower bound > 0.5.

### W (power of the refit test at n = 450)
- **Data-generating process.**
  - Draw 450 rows (with replacement) of the real metadata X: task, log words, chunks.
  - f(X) = linear predictor of the logistic metadata model fitted once on all 450 real responses.
  - z ~ N(0, 1), independent of X.
  - Label y ~ Bernoulli(sigmoid(f(X) + β·z)).
  - Detector score s = f(X) + z.
- **Planted increment** = population AUROC of (f + βz) minus population AUROC of f, from 200,000 simulated rows. β is solved for targets 0, 0.02, 0.035 and 0.05.
- **Runs:** 100 datasets per target, each through the exact Gate R2 tool command.
- **Detection** = the tool's primary verdict: increment interval lower bound > 0.
- **Report:** detection rate per target, with its binomial SE (about 5 points at 50%). Target 0 gives the false-detection rate.

### L (length control)
- **Statistic, fixed now:** the within-task pair AUROC of the held-out ReDeEP score after residualising it on log word count within each task. Per seed and fold, fit a per-task linear regression of the score on log words on the training rows and residualise the test rows. The 20 seeds and the Gate R bootstrap are as in P2.
- The same statistic is computed for LettuceDetect and HHEM.
- Only this statistic is reported.

### Figure
A descriptive figure of numbers already in the paper or produced above. It is not a readout.

## Decision rules (fixed now)

**P: what changes in the paper.**
- **LettuceDetect passes, HHEM either way:** add a positive-control paragraph (Section 4) and a table row. Write "the same audit on the same 450 responses passes a fine-tuned detector", with its numbers, and report HHEM as it comes out. The title and the ReDeEP claims are unchanged.
- **Both pass:** as above, both reported.
- **Both fail:** the abstract must say that at n = 450 the audit also failed to pass two fine-tuned detectors. The title changes from "the Detector Does Not Beat Task Metadata" to "the Detector Is Not Shown to Beat Task Metadata". Limitation (iii) must say that the null mostly reflects the test's power at this size.
- **LettuceDetect fails and HHEM passes:** reported as is. Same consequence as LettuceDetect passing, plus a sentence on why.

**W: what changes in the paper.**
- **Detection at 0.035 below 50%:** limitation (iii) must say that the refit test at n = 450 detects an increment of 0.035 less than half the time. The paper must not describe the 7B null as evidence of absence.
- **Detection at 0.035 at or above 80%:** report that an increment as large as the interval's upper bound would usually have been detected.
- **In between:** report the number.
- **False-detection rate at 0 above 10%:** report it as a caveat on the refit test.
- The full curve is reported in every case.

**L: what changes in the paper.**
- The value and interval are reported next to the within-task 0.55.
- If the residualised interval lies entirely above the unresidualised point estimate, or entirely below 0.5, the within-task sentence changes accordingly.
- Otherwise "within a task its ranked components do no better than random ones" stays.

Whatever the outcome, it is reported. No other analysis under this gate. GPU items (validation-set protocol re-run, Llama-3-8B) are not part of this gate.
