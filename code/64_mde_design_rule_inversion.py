"""
Paper 1 -- P2.10. Invert the exact direction-validity gate table (code/51)
into a design rule: given a target true AUROC A, a false-accept ceiling
epsilon at the ``>=0.75'' gate rule, and a target power beta, what is the
minimum number of held-out POSITIVES needed (at ample negatives)?

code/51 computes points on this surface (e.g. n_+=10, n_-=475: MDE=0.652,
FA(>=0.75)=0.3%, power@0.75=0.89) but never states the general rule. This
script scans n_+ over a small grid at a fixed ample negative count
(n_-=100 -- code/51's own Table B shows most of the gain from adding
negatives arrives by n_-=60, so 100 is already in the saturated regime)
and reports, for a small grid of (A, epsilon), the minimum n_+ clearing
both a false-accept ceiling and 80% power simultaneously -- turning the
diagnostic table into a lookup a practitioner can use to plan a holdout
size in advance, rather than only audit one after the fact.

Same exact-null and Monte-Carlo-power machinery as code/51, deliberately
scaled down (n_neg=100 not 475-507; N_MC=50,000 not 2,000,000; 6 n_+
values not a fine grid; 3 target AUROCs not 7) because this script
evaluates many more (n_+, A) cells than code/51 and the MC step's cost
scales with n_+ * n_neg * n_mc -- code/51 itself reports its own n=110
row (n_+=30, n_neg=80, 7 AUROCs, 2,000,000 draws) did not finish in 30
minutes, so a plain re-use of its parameters over a larger grid is not
tractable here. What is preserved exactly is the method: the same exact
Mann-Whitney null and the same binormal-alternative Monte Carlo power
estimator, at parameters chosen to finish in minutes rather than hours.
"""
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "mde_design_rule_inversion.json"

N_NEG_AMPLE = 100
N_MC = 50_000
RNG = np.random.default_rng(11)

TARGET_AUROCS = [0.75, 0.80, 0.90]
EPSILONS = [0.05, 0.01]
BETA = 0.80
N_POS_GRID = [3, 5, 8, 10, 15, 20]


def exact_u_null(n_pos, n_neg):
    f = [[None] * (n_neg + 1) for _ in range(n_pos + 1)]
    for m in range(n_pos + 1):
        for n in range(n_neg + 1):
            arr = np.zeros(m * n + 1, dtype=object)
            if m == 0 or n == 0:
                arr[0] = 1
            else:
                a = f[m - 1][n]
                b = f[m][n - 1]
                for u, c in enumerate(a):
                    if c:
                        arr[u + n] += c
                for u, c in enumerate(b):
                    if c:
                        arr[u] += c
            f[m][n] = arr
    counts = f[n_pos][n_neg]
    total = comb(n_pos + n_neg, n_pos)
    assert int(sum(counts)) == total
    return np.array([float(c) / total for c in counts])


def mc_auroc(n_pos, n_neg, true_auroc, n_mc=N_MC):
    mu = sqrt(2.0) * norm.ppf(true_auroc)
    max_elems_per_chunk = 200_000_000
    chunk = max(1, min(n_mc, max_elems_per_chunk // max(1, n_pos * n_neg)))
    out = np.empty(n_mc, dtype=np.float64)
    start = 0
    while start < n_mc:
        end = min(n_mc, start + chunk)
        pos = RNG.normal(mu, 1.0, size=(end - start, n_pos))
        neg = RNG.normal(0.0, 1.0, size=(end - start, n_neg))
        u = (pos[:, :, None] > neg[:, None, :]).sum(axis=(1, 2))
        out[start:end] = u / (n_pos * n_neg)
        start = end
    return out


def false_accept_at_075(n_pos, n_neg, pmf, grid):
    tail = np.cumsum(pmf[::-1])[::-1]
    idx = np.searchsorted(grid, 0.75 - 1e-12)
    return float(tail[idx])


def power_at(n_pos, n_neg, pmf, grid, true_auroc):
    tail = np.cumsum(pmf[::-1])[::-1]
    ok = np.where(tail <= 0.05)[0]
    if not len(ok):
        return None
    crit = grid[int(ok[0])]
    sim = mc_auroc(n_pos, n_neg, true_auroc)
    return float((sim >= crit - 1e-12).mean())


def main():
    # Precompute exact null + FA + power for every n_pos in the grid at n_neg=N_NEG_AMPLE (100).
    rows = {}
    for n_pos in N_POS_GRID:
        pmf = exact_u_null(n_pos, N_NEG_AMPLE)
        grid = np.arange(n_pos * N_NEG_AMPLE + 1) / (n_pos * N_NEG_AMPLE)
        fa75 = false_accept_at_075(n_pos, N_NEG_AMPLE, pmf, grid)
        powers = {A: power_at(n_pos, N_NEG_AMPLE, pmf, grid, A) for A in TARGET_AUROCS}
        rows[n_pos] = {"fa_ge_075": fa75, "power": powers}
        print(f"n_pos={n_pos}: FA(>=0.75)={fa75:.4f}, "
              f"power={{{', '.join(f'{A}:{p:.3f}' for A, p in powers.items())}}}", flush=True)

    # Precision check against code/51's own reported cells at n_pos=3 and 10 (n_neg=475).
    check_pmf_3 = exact_u_null(3, 475)
    check_grid_3 = np.arange(3 * 475 + 1) / (3 * 475)
    check_fa_3 = false_accept_at_075(3, 475, check_pmf_3, check_grid_3)
    print(f"\nPrecision check n_pos=3,n_neg=475: FA(>=0.75)={check_fa_3:.4f} "
          f"(code/51 reports 0.071)")

    design_rule = {}
    for A in TARGET_AUROCS:
        for eps in EPSILONS:
            min_n_pos = None
            for n_pos in N_POS_GRID:
                if rows[n_pos]["fa_ge_075"] <= eps and (rows[n_pos]["power"][A] or 0) >= BETA:
                    min_n_pos = n_pos
                    break
            design_rule[f"A={A}_eps={eps}"] = {
                "target_auroc": A, "false_accept_ceiling": eps, "target_power": BETA,
                "min_n_pos_at_n_neg_ample": min_n_pos,
            }
            print(f"A={A}, FA<={eps}, power>={BETA}: min n_+ = {min_n_pos} (at n_-={N_NEG_AMPLE})")

    out = {
        "n_neg_ample": N_NEG_AMPLE, "n_mc": N_MC, "beta": BETA,
        "n_pos_grid": N_POS_GRID, "target_aurocs": TARGET_AUROCS, "epsilons": EPSILONS,
        "rows_by_n_pos": {str(k): v for k, v in rows.items()},
        "design_rule_min_n_pos": design_rule,
        "precision_check_n3_n475_fa075": check_fa_3,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
