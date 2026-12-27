# Gate N: fully nested increment for ReDeEP (redacted copy: the heading's attribution line is removed; the rest is unchanged, so its hash differs from the frozen one)

Status: written 24 Dec 2026 before any run. Frozen with code/reanalysis_nested.py (hashes in GATE_nested.FROZEN.txt).

## The concern
In Appendix D (shared-fold re-analysis), the stacked model (metadata + detector) is fitted on training-fold rows whose detector scores come from a head/layer ranking fitted on those same rows. So the training rows' detector feature has already seen their labels: a two-stage dependency.
- The paper says this "can bias the increment in either direction" but does not remove it.
- Only ReDeEP is affected. Its components are ranked on the evaluation responses.
- The other five detectors enter as scores fixed before evaluation and are not refitted on these labels: LUMINA is training-free; TPA, LettuceDetect and RAGLens were fitted on RAGTruth's training split only; HHEM is external.
- The rows "Detector minus metadata" (d1) are also unaffected. The detector's test scores come from rankings fitted on the training folds only, and no stacking is involved.

## Fix (fully nested)
Same 20 seeds and the same shared stratified outer folds as Appendix D (reanalysis.py).
In each outer fold:
- (a) Rank and scale on the outer-training chunks, then score the outer-test responses. Same as before.
- (b) Inside the outer-training responses, run 5 inner stratified folds (random_state = seed). Each inner fold ranks and scales on inner-training chunks and scores its inner-test responses. This gives held-out detector scores for every outer-training response.
- (c) Fit the stacked logistic model on outer-training rows, using metadata plus the inner held-out scores.
- (d) Apply it to outer-test rows, using metadata plus the scores from (a).

Settings: published counts and weights (7B: 3, 4, 0.6, 1; 13B: 9, 3, 1.8, 1).
Intervals: the same 2,000-resample bootstrap of responses as Appendix D (seed 12345).

## Readouts (7B released scores; 13B our scores)
- "Increment over metadata, per fold (nested)" and "pooled (nested)", with 95% intervals.
- The non-nested values are recomputed in the same run to check reproduction. The table values must reproduce to within 0.001; if not, STOP.

## Rules (fixed before running)
- **7B.** The paper claims no established increment: the interval reaches 0, and an increment up to 0.035 is not excluded.
  - If both nested intervals include 0: the claim stands. The appendix adds the nested rows.
  - If either nested interval excludes 0 (either direction): the text changes to report that the nested analysis finds an increment of that sign and size. The abstract and §5 wording are revised to match.
- **13B.** The paper claims adding the detector to metadata changes nothing detectable.
  - If both nested intervals include 0: the claim stands. Otherwise it is revised as for 7B.
- The refit-based tool increment (baseline-increment 0.13.0) runs on held-out scores averaged over seeds. Its own cross-validation is not nested inside the ranking, so it carries the same two-stage dependency. The text will say so and point to the nested rows as the analysis that removes it. The tool is not re-run.
