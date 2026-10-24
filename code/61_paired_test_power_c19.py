"""
Paper 1 -- P2.4. Power / minimum-detectable-effect for the paired
16-category test underlying the estimand-matched training-overlap residual
(§sec:logo, code/52; the review's C19).

The paired test (Wilcoxon signed-rank, exact, with a paired t-test as a
secondary check) compares LOGO's per-category AUROC against a standard-CV
estimand-matched per-category AUROC over the same 16 usable categories.
All four cells report p in [0.15, 0.85] and are read as "the residual is
indistinguishable from zero." That is correct but, at n=16 paired
categories with residual SD 0.16-0.32 (results/
estimand_matched_within_topic_auroc.json), the test's power to detect a
real, moderate effect is not itself reported. This script computes it: for
each of the four cells, the minimum paired-mean difference detectable at
80% power (two-sided alpha=0.05, one-sample t-test on the 16 per-category
residuals, the textbook approximation for the paired design), plus the
achieved power against the paper's own previously-reported (and retracted)
"training overlap" effect size (0.06-0.20 AUROC), to show concretely that
this test could not have distinguished that retracted effect from zero
either, even had it been real.

No new activations: reads results/estimand_matched_within_topic_auroc.json,
already produced by code/52 from cached features.
"""
import json
from pathlib import Path

from statsmodels.stats.power import TTestPower

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "results" / "estimand_matched_within_topic_auroc.json"
OUT_PATH = ROOT / "results" / "paired_test_power_c19.json"

ALPHA = 0.05
TARGET_POWER = 0.80
N = 16
RETRACTED_EFFECT_LOW, RETRACTED_EFFECT_HIGH = 0.06, 0.20


def main():
    d = json.load(open(IN_PATH))
    power_calc = TTestPower()
    out = {"alpha": ALPHA, "target_power": TARGET_POWER, "n": N,
           "retracted_effect_range_checked": [RETRACTED_EFFECT_LOW, RETRACTED_EFFECT_HIGH],
           "cells": {}}

    for key, cell in d["cells"].items():
        assert cell["n_usable_categories"] == N
        sd = cell["matched_residual_sd"]

        # MDE in Cohen's d, then rescaled to raw AUROC units via this cell's SD
        mde_d = power_calc.solve_power(effect_size=None, nobs=N, alpha=ALPHA,
                                        power=TARGET_POWER, alternative="two-sided")
        mde_raw = mde_d * sd

        power_low = power_calc.solve_power(effect_size=RETRACTED_EFFECT_LOW / sd, nobs=N,
                                            alpha=ALPHA, power=None, alternative="two-sided")
        power_high = power_calc.solve_power(effect_size=RETRACTED_EFFECT_HIGH / sd, nobs=N,
                                             alpha=ALPHA, power=None, alternative="two-sided")

        out["cells"][key] = {
            "residual_sd": sd, "residual_mean": cell["matched_residual_mean"],
            "mde_cohens_d_at_80pct_power": float(mde_d),
            "mde_raw_auroc_at_80pct_power": float(mde_raw),
            "power_against_retracted_0.06": float(power_low),
            "power_against_retracted_0.20": float(power_high),
        }
        print(f"{key}: SD={sd:.4f}, MDE@80% power = {mde_raw:.4f} AUROC "
              f"(d={mde_d:.3f}); power against a real 0.06 effect = {power_low:.3f}, "
              f"against 0.20 = {power_high:.3f}", flush=True)

    mde_vals = [c["mde_raw_auroc_at_80pct_power"] for c in out["cells"].values()]
    p_low_vals = [c["power_against_retracted_0.06"] for c in out["cells"].values()]
    p_high_vals = [c["power_against_retracted_0.20"] for c in out["cells"].values()]
    out["summary"] = {
        "mde_range": [min(mde_vals), max(mde_vals)],
        "power_against_0.06_range": [min(p_low_vals), max(p_low_vals)],
        "power_against_0.20_range": [min(p_high_vals), max(p_high_vals)],
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")
    print(f"MDE range at 80% power: {out['summary']['mde_range']}")
    print(f"Power range against retracted 0.06-0.20 effect: "
          f"{out['summary']['power_against_0.06_range']} to {out['summary']['power_against_0.20_range']}")


if __name__ == "__main__":
    main()
