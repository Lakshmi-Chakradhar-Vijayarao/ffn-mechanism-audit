"""
Paper 1 -- Priority-1 remediation, item 3: a threshold-based test of A2,
alongside (not replacing) the existing Spearman monotonicity test.

MOTIVATION
----------
code/68 and code/68b test A2 ("a direction that fails a held-out gate is
unlikely to be causally effective when patched") only via Spearman rank
correlation between held-out AUROC and flip rate across 30
deliberately-corrupted directions per cell (L8 FFN and L9 FFN, c=40). But
A2's own stated prose form is arguably a THRESHOLD claim ("fails ... is
unlikely to be effective"), not a monotonicity claim -- a direction could
show zero rank correlation between AUROC and flip rate above the gate
threshold while still being true that directions which fail the gate
underperform those that pass it. This script adds that test, reusing the
SAME 30-directions-per-cell data code/68/68b already generated (no new
generation; this is pure re-analysis of results/a2_dose_response_test.json
and results/a2_dose_response_test_L9.json).

TWO THRESHOLDS REPORTED
------------------------
1. "Stated gate rule" -- this paper's own MDE-AUROC for the identical
   3-positive:475-negative enlarged holdout these dose-response tests
   already score against (Table~mde, block B, last row): MDE-AUROC =
   0.779, the smallest held-out AUROC that is significant at one-sided
   alpha=0.05 under the exact permutation null. This is the only threshold
   this paper has actually derived and named a "gate" anywhere (line ~812
   of main.tex explicitly says the naive "AUROC>0.5" rule "was never a
   gate"), so it is the threshold most faithful to A2's own wording. It
   produces a heavily imbalanced split (only 1/30 directions clear it at
   L8, 3/30 at L9), which this script discloses rather than hides -- a
   two-group test at L8 under this threshold is not stably estimable at
   n=1 vs n=29.
2. "Naive chance" (AUROC > 0.5) -- explicitly NOT a designed gate (per the
   paper's own text above), included only as a secondary, more balanced
   split (15 vs 15 at L8, 12 vs 18 at L9) so the threshold framing can
   also be checked where group sizes support a stable comparison.

For each threshold and cell, this reports: n per group, mean flip rate per
group, a two-sided Welch's t-test, and a two-sided Mann-Whitney U test
(the latter more appropriate given n as small as 1-3 in the "passes"
group and no distributional assumption).

OUTPUT
------
results/a2_threshold_test.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_PATH = RESULTS / "a2_threshold_test.json"

STATED_GATE_MDE_AUROC = 0.779  # Table~mde, block B, n+=3:n-=475, one-sided alpha=0.05
NAIVE_CHANCE = 0.5

CELLS = [
    ("L8_ffn_c40", RESULTS / "a2_dose_response_test.json"),
    ("L9_ffn_c40", RESULTS / "a2_dose_response_test_L9.json"),
]


def compare(passed, failed):
    out = {
        "n_pass": len(passed), "n_fail": len(failed),
        "mean_pass": float(np.mean(passed)) if passed else None,
        "mean_fail": float(np.mean(failed)) if failed else None,
        "mean_diff_pass_minus_fail": (float(np.mean(passed) - np.mean(failed))
                                       if passed and failed else None),
    }
    if len(passed) >= 2 and len(failed) >= 2:
        t_stat, t_p = ttest_ind(passed, failed, equal_var=False)
        u_stat, u_p = mannwhitneyu(passed, failed, alternative="two-sided")
        u_stat_g, u_p_g = mannwhitneyu(passed, failed, alternative="greater")
        out.update({
            "welch_t": float(t_stat), "welch_p_two_sided": float(t_p),
            "mannwhitney_u": float(u_stat), "mannwhitney_p_two_sided": float(u_p),
            "mannwhitney_p_one_sided_pass_greater": float(u_p_g),
            "stable_estimate": True,
        })
    else:
        out.update({"stable_estimate": False,
                     "note": "fewer than 2 directions in one group; two-sample test not stably estimable"})
    return out


def main():
    out = {"stated_gate_mde_auroc": STATED_GATE_MDE_AUROC, "naive_chance_threshold": NAIVE_CHANCE, "cells": {}}
    for cell_name, path in CELLS:
        d = json.load(open(path))
        dirs = d["directions"]
        flip = np.array([x["flip_rate"] for x in dirs])
        auroc = np.array([x["held_out_auroc"] for x in dirs])
        valid = ~np.isnan(flip)
        flip, auroc = flip[valid], auroc[valid]

        cell_out = {"n_directions": int(len(flip)), "spearman_rho_reference": d["spearman_rho"],
                    "spearman_p_reference": d["spearman_p"]}
        for thresh, key in ((STATED_GATE_MDE_AUROC, "stated_gate_rule"), (NAIVE_CHANCE, "naive_chance_rule")):
            passed = flip[auroc >= thresh].tolist()
            failed = flip[auroc < thresh].tolist()
            cell_out[key] = compare(passed, failed)
        out["cells"][cell_name] = cell_out
        print(f"{cell_name}:")
        for key in ("stated_gate_rule", "naive_chance_rule"):
            c = cell_out[key]
            if c["stable_estimate"]:
                print(f"  {key}: n_pass={c['n_pass']} n_fail={c['n_fail']} "
                      f"mean_pass={c['mean_pass']:.4f} mean_fail={c['mean_fail']:.4f} "
                      f"Welch t={c['welch_t']:.3f} p={c['welch_p_two_sided']:.4f} "
                      f"MW U={c['mannwhitney_u']:.1f} p={c['mannwhitney_p_two_sided']:.4f}")
            else:
                print(f"  {key}: n_pass={c['n_pass']} n_fail={c['n_fail']} -- not stably estimable "
                      f"(mean_pass={c['mean_pass']}, mean_fail={c['mean_fail']:.4f})")

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
