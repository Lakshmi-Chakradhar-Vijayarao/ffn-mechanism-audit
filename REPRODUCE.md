# Reproducing this paper

Three entry points, depending on what you need:

- **Verify a reported number without GPU access.** Every number in the paper
  traces to a small, included `results/*.json` file (or, for the four
  GPU-dependent runs, a JSON under `kaggle_kernels/*/output/`). See the
  README's "Verifying a reported number without GPU access" section for how
  to find the right file, and "Superseded artifacts, retained deliberately"
  for the two diagnostics that are kept but no longer load-bearing.
- **Re-run a script locally.** Most of `code/*.py` are plain CPU jobs over
  the cached `results/*.json` / feature files and need no GPU; see the
  README's "What's included" and "What's excluded, and why" sections for
  which scripts need GPU access, sibling-project dependencies, or a
  regenerated feature cache.
- **Re-run everything from scratch on GPU.** See
  [`KAGGLE_RUN_INSTRUCTIONS.md`](KAGGLE_RUN_INSTRUCTIONS.md) for the original
  cross-architecture replication runbook, and the `kaggle_kernels/` directory
  itself (one subdirectory per kernel, each with its script, metadata, and
  downloaded output) for the complete, current set of GPU runs this paper
  depends on.

For the full claim-to-script-to-artifact map — every reported number, which
script produced it, and which JSON it lives in — see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). The paper's **Reproducibility
Map** appendix (`\label{app:repro}` in `draft/latex/main.tex`) carries only
the two facts that scope reproduction scientifically (the four scripts needing
an unshipped sibling repository, and the `.npz` cache exclusion) and points
there.

Two further supplementary documents hold material relocated out of the
compiled PDF by a length-compression pass, neither of which is needed to
verify any number the paper reports:

- [`CORRECTION_HISTORY_FULL.md`](CORRECTION_HISTORY_FULL.md) — the full prose
  narrative behind the paper's correction-history table (Appendix G).
- [`SUPPLEMENTARY_CONTROLS.md`](SUPPLEMENTARY_CONTROLS.md) — difficulty-matched
  and adversarial controls, cross-architecture sample composition, and the
  per-cell detail of several sweeps whose findings stay in the paper.
