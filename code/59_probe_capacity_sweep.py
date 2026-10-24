"""
Paper 1 -- P1.6. Probe-capacity control: does the reported passive-probe
AUROC depend on regularization strength or on using a linear model at all?

Review spec (H9, "Sweep C in {0.01, 0.1, 1, 10} and add one non-linear probe
(small MLP) at the two GPT-2 layers under both labels"). "The two GPT-2
layers" are L8 and L9 -- the layers used throughout the causal-patching
section (§sec:causal) and the layers this paper's own gate (§sec:gate) is
computed at. code/02/code/49's probe uses logistic regression with C=1.0
and a StandardScaler; that convention was never varied. At n_+=27 (judge
label) in a 768-dim space, capacity matters in principle: an
under-regularized probe could look artificially strong from overfitting an
n=27 positive class, or an over-regularized one could understate a real
signal. This script checks whether the paper's qualitative conclusions
(component ordering, above-chance vs. chance) are stable across capacity.

For each of L8/L9, FFN/Attn, judge/Jaccard label: sweep logistic-regression
C in {0.01, 0.1, 1, 10} (identical Pipeline/CV protocol to code/49, mean
over the same 6 CV fold seeds), and add one small MLP
(hidden_layer_sizes=(16,), alpha=1e-2, identical StandardScaler + 5-fold CV)
as the one non-linear probe the review specifies.

No new activations: reuses results/gpt2_meanpool.npz (mean-pooled FFN/Attn
features, all 12 layers, same array code/49/56 use).
"""
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
VENDORED = ROOT / "results" / "vendored_mech_int"
CACHE = ROOT / "results" / "gpt2_meanpool.npz"
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
OUT_PATH = ROOT / "results" / "probe_capacity_sweep.json"

SEEDS = list(range(6))
CODE02_SEED = 42
C_GRID = [0.01, 0.1, 1.0, 10.0]
LAYER_INDICES = (8, 9)  # L8, L9 -- the layers used throughout secs:gate,causal


def make_lr_pipeline(C):
    return Pipeline([("scaler", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000, random_state=42, C=C))])


def make_mlp_pipeline(seed):
    return Pipeline([("scaler", StandardScaler()),
                      ("clf", MLPClassifier(hidden_layer_sizes=(16,), alpha=1e-2,
                                            max_iter=2000, random_state=seed))])


def cv_auroc(pipeline, X, y, seed):
    actual = max(2, min(5, int(y.sum()), int((y == 0).sum())))
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    cv = cross_validate(pipeline, X, y, cv=skf,
                        scoring={"auroc": make_scorer(roc_auc_score, response_method="predict_proba")})
    return float(cv["test_auroc"].mean())


def sweep_seeds(make_pipeline_fn, X, y):
    at42 = cv_auroc(make_pipeline_fn(CODE02_SEED), X, y, CODE02_SEED)
    across = np.array([cv_auroc(make_pipeline_fn(s), X, y, s) for s in SEEDS])
    return {"auroc_seed42": at42, "auroc_seedsweep_mean": float(across.mean()),
            "auroc_seedsweep_sd": float(across.std(ddof=1))}


def main():
    with open(VENDORED / "labeled.pkl", "rb") as f:
        labeled = pickle.load(f)
    jaccard = np.array(labeled["labels"])
    judge = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    assert len(judge) == len(jaccard) == 534

    z = np.load(CACHE)
    ffn, attn, labels_chk = z["ffn"], z["attn"], z["labels"]
    assert np.array_equal(labels_chk, jaccard)

    results = {"c_grid": C_GRID, "layers": list(LAYER_INDICES), "cells": {}}

    for li in LAYER_INDICES:
        for comp, arr in (("ffn", ffn), ("attn", attn)):
            X = arr[:, li, :]
            for lname, lab in (("jaccard", jaccard), ("judge", judge)):
                key = f"L{li}_{comp}_{lname}"
                cell = {"logreg_by_C": {}, "mlp": {}}
                for C in C_GRID:
                    s = sweep_seeds(lambda seed, C=C: make_lr_pipeline(C), X, lab)
                    cell["logreg_by_C"][str(C)] = s
                    print(f"{key}: C={C:<5} AUROC seed42={s['auroc_seed42']:.4f} "
                          f"seedsweep={s['auroc_seedsweep_mean']:.4f}+/-{s['auroc_seedsweep_sd']:.4f}",
                          flush=True)
                mlp_s = sweep_seeds(make_mlp_pipeline, X, lab)
                cell["mlp"] = mlp_s
                print(f"{key}: MLP(16)   AUROC seed42={mlp_s['auroc_seed42']:.4f} "
                      f"seedsweep={mlp_s['auroc_seedsweep_mean']:.4f}+/-{mlp_s['auroc_seedsweep_sd']:.4f}",
                      flush=True)
                c_vals = np.array([cell["logreg_by_C"][str(C)]["auroc_seedsweep_mean"] for C in C_GRID])
                cell["logreg_range_across_C"] = {"min": float(c_vals.min()), "max": float(c_vals.max()),
                                                  "spread": float(c_vals.max() - c_vals.min())}
                cell["mlp_minus_logreg_c1"] = float(mlp_s["auroc_seedsweep_mean"] -
                                                     cell["logreg_by_C"]["1.0"]["auroc_seedsweep_mean"])
                results["cells"][key] = cell

    # summary: largest spread across C, and largest |MLP - C=1.0| gap, over all cells
    spreads = {k: v["logreg_range_across_C"]["spread"] for k, v in results["cells"].items()}
    mlp_gaps = {k: v["mlp_minus_logreg_c1"] for k, v in results["cells"].items()}
    results["summary"] = {
        "max_spread_across_C": max(spreads.values()), "max_spread_cell": max(spreads, key=spreads.get),
        "max_abs_mlp_gap": max(abs(v) for v in mlp_gaps.values()),
        "max_abs_mlp_gap_cell": max(mlp_gaps, key=lambda k: abs(mlp_gaps[k])),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")
    print(f"\nSUMMARY: max AUROC spread across C in any cell = "
          f"{results['summary']['max_spread_across_C']:.4f} ({results['summary']['max_spread_cell']})")
    print(f"Max |MLP - logreg(C=1.0)| in any cell = "
          f"{results['summary']['max_abs_mlp_gap']:.4f} ({results['summary']['max_abs_mlp_gap_cell']})")


if __name__ == "__main__":
    main()
