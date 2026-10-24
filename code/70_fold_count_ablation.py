"""
Paper 1 -- Item 7 of the maximum-rigor remediation pass: does the
fold-seed instability finding (Sec 4.5/§foldseed) also depend on fold
COUNT, not just fold seed?

MOTIVATION
----------
code/50 shows a single CV fold seed moves GPT-2's component AUROC by
0.055-0.100 (SD 0.013-0.022 over 50 seeds) at 5-fold CV -- already larger
than the 0.003-0.011 margins this paper compares. That entire analysis
fixes K=5. At the judge label's n_+=27 (GPT-2, full 534-item pool), K=5
puts only ~5-6 positives in most folds' test set; K=10 halves that
further; leave-one-out (LOO) removes fold-composition randomness
entirely (deterministic, one held-out point per fold) but changes the
estimator's bias/variance profile in a different way. This script reruns
the identical AUROC-probe protocol at K in {5, 10, LOO} on the judge
label (n_+=27) at GPT-2's established peak layers (L8, L9) for both
components, over the same 50-seed sweep as code/50 (LOO has no seed --
it is deterministic given the data), so the paper's fold-seed finding
can be read alongside a fold-COUNT finding rather than leaving fold count
unexamined.

Two aggregation conventions are reported at each K (matching code/50's
own distinction, itself decomposed in that script): "mean of per-fold
AUROCs" and "pooled out-of-fold AUROC" (a single AUROC over all points'
out-of-fold scores pooled together). LOO can only report the pooled
convention (each fold's test set has one point, so a per-fold AUROC is
undefined).

No new model inference: reuses results/gpt2_meanpool.npz (mean-pooled
FFN/Attn features, all 12 layers, 534 items) and
results/gpt2_full_534_judge_labels.json (judge labels, same item order).
"""
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import (LeaveOneOut, StratifiedKFold,
                                      cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "fold_count_ablation.json"
N_SEEDS = 50
SEEDS = list(range(N_SEEDS))
LAYERS = (8, 9)


def make_probe():
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0))])


def mean_of_folds(X, y, seed, n_splits):
    actual = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    cv = cross_validate(make_probe(), X, y, cv=skf,
                        scoring={"auroc": make_scorer(roc_auc_score, response_method="predict_proba")})
    return float(cv["test_auroc"].mean()), actual


def pooled_oof(X, y, seed, n_splits):
    actual = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    proba = cross_val_predict(make_probe(), X, y, cv=skf, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba)), actual


def loo_pooled(X, y):
    loo = LeaveOneOut()
    proba = cross_val_predict(make_probe(), X, y, cv=loo, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def main():
    z = np.load(ROOT / "results" / "gpt2_meanpool.npz")
    ffn_all, attn_all = z["ffn"], z["attn"]
    jl = json.load(open(ROOT / "results" / "gpt2_full_534_judge_labels.json"))
    y = np.array(jl["judge_labels"])
    valid = y != -1
    y = y[valid]
    print(f"Judge label: n={len(y)}, n_correct={int(y.sum())}, n_hallucinated={int((y==0).sum())}", flush=True)
    assert int(y.sum()) == 27, f"expected n_+=27, got {int(y.sum())}"

    out = {"n_positives": 27, "n_negatives": int((y == 0).sum()), "layers": list(LAYERS),
           "n_seeds": N_SEEDS, "results": {}}

    for layer in LAYERS:
        for comp_name, arr_all in (("ffn", ffn_all), ("attn", attn_all)):
            X = arr_all[valid, layer, :]
            key = f"L{layer}_{comp_name}"
            entry = {}

            for K in (5, 10):
                mof_vals, mof_actual = [], []
                pool_vals, pool_actual = [], []
                results = Parallel(n_jobs=6)(delayed(mean_of_folds)(X, y, s, K) for s in SEEDS)
                for v, a in results:
                    mof_vals.append(v); mof_actual.append(a)
                results2 = Parallel(n_jobs=6)(delayed(pooled_oof)(X, y, s, K) for s in SEEDS)
                for v, a in results2:
                    pool_vals.append(v); pool_actual.append(a)
                mof_vals = np.array(mof_vals)
                pool_vals = np.array(pool_vals)
                entry[f"K{K}"] = {
                    "actual_n_splits_used": mof_actual[0],
                    "mean_of_folds": {"mean": float(mof_vals.mean()), "sd": float(mof_vals.std(ddof=1)),
                                      "min": float(mof_vals.min()), "max": float(mof_vals.max()),
                                      "range": float(mof_vals.max() - mof_vals.min())},
                    "pooled_oof": {"mean": float(pool_vals.mean()), "sd": float(pool_vals.std(ddof=1)),
                                   "min": float(pool_vals.min()), "max": float(pool_vals.max()),
                                   "range": float(pool_vals.max() - pool_vals.min())},
                }
                print(f"{key} K={K} (actual folds used={mof_actual[0]}): "
                      f"mean-of-folds {mof_vals.mean():.4f}+/-{mof_vals.std(ddof=1):.4f} "
                      f"[{mof_vals.min():.4f},{mof_vals.max():.4f}] | "
                      f"pooled-OOF {pool_vals.mean():.4f}+/-{pool_vals.std(ddof=1):.4f} "
                      f"[{pool_vals.min():.4f},{pool_vals.max():.4f}]", flush=True)

            loo_auroc = loo_pooled(X, y)
            entry["LOO"] = {"pooled_oof_auroc": loo_auroc, "n_folds": int(len(y)),
                             "note": "deterministic (no seed dependence); per-fold AUROC undefined at 1 test point/fold"}
            print(f"{key} LOO: pooled-OOF AUROC = {loo_auroc:.4f} (n_folds={len(y)}, no seed)", flush=True)

            out["results"][key] = entry

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
