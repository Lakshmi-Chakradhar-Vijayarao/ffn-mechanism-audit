"""
Paper 1 -- P2.2. A random-drop-11-positives control for the passive probe's
AUROC gain under the adjudicated judge label.

Motivation. Correcting the judge label (16 true positives, 11 relabeled
hallucinated per code/55's audit) changes the passive probe's AUROC against
that label. But ANY relabeling that removes 11 of the 27 nominal positives
shrinks the positive class and could move the AUROC for reasons that have
nothing to do with which 11 are dropped (fewer folds' worth of signal,
different fold compositions, etc.). This script asks: is the observed gain
from dropping the specific 11 adjudicated-wrong items distinguishable from
the gain produced by dropping 11 *uniformly random* of the 27 positives?

Method. For GPT-2 layers 5 (this paper's own full-pool judge-label peak for
both components), 8 and 9 (the layers secs:gate/causal patch), both
components (FFN, Attn):
  1. Compute the probe AUROC against the un-adjudicated 27-positive judge
     label (code/02/49's exact protocol, seed 42 for speed -- this control
     needs many repeats, so we use the single code/02 seed rather than the
     6-seed sweep used elsewhere; code/56/59 already establish that a single
     seed is directionally informative even though its point value moves).
  2. Compute the same AUROC against the corrected 16-positive label (the 11
     adjudicated-wrong items relabeled 0). The "observed gain" is (2)-(1).
  3. Build a null of 1000 draws: for each draw, pick a uniformly random set
     of 11 of the 27 positives, relabel them 0, and recompute the AUROC gain
     versus the original 27-positive label. This null shares everything with
     the real correction except *which* 11 are dropped.
  4. Report the percentile of the observed (adjudicated) gain within this
     null -- i.e., what fraction of random 11-drops produce an equal or
     larger gain.

No new activations: reuses results/gpt2_meanpool.npz.
"""
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
VENDORED = ROOT / "results" / "vendored_mech_int"
CACHE = ROOT / "results" / "gpt2_meanpool.npz"
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
AUDIT_PATH = ROOT / "results" / "judge_positive_class_audit.json"
OUT_PATH = ROOT / "results" / "random_drop11_control.json"

CODE02_SEED = 42
N_RANDOM = 1000
RNG = np.random.default_rng(2026)
# L5: this paper's own full-pool judge-label peak layer for both components
# (sec:degeneracy); L8/L9: the layers secs:gate/causal patch. Restricting to
# these three (of twelve) keeps the 1000-draw null tractable (~0.05s/probe
# call * 1000 draws * 6 cells ~= 5 minutes) while covering every layer this
# paper's own headline judge-label numbers are computed at.
LAYERS_OF_INTEREST = (5, 8, 9)


def probe_auroc(X, y, seed):
    actual = max(2, min(5, int(y.sum()), int((y == 0).sum())))
    p = Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0))])
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    cv = cross_validate(p, X, y, cv=skf,
                        scoring={"auroc": make_scorer(roc_auc_score, response_method="predict_proba")})
    return float(cv["test_auroc"].mean())


def main():
    judge = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    audit = json.load(open(AUDIT_PATH))
    wrong_idx = np.array(audit["wrong_item_indices"])
    assert len(wrong_idx) == 11

    positives = np.where(judge == 1)[0]
    assert len(positives) == 27
    assert set(wrong_idx.tolist()) <= set(positives.tolist())

    corrected = judge.copy()
    corrected[wrong_idx] = 0
    assert int(corrected.sum()) == 16

    z = np.load(CACHE)
    ffn, attn, labels_chk = z["ffn"], z["attn"], z["labels"]
    n_layers = ffn.shape[1]

    results = {"n_random": N_RANDOM, "seed": CODE02_SEED, "cells": {}}
    gains_all = []
    percentiles_all = []

    for li in LAYERS_OF_INTEREST:
        for comp, arr in (("ffn", ffn), ("attn", attn)):
            X = arr[:, li, :]
            auroc_orig = probe_auroc(X, judge, CODE02_SEED)
            auroc_corrected = probe_auroc(X, corrected, CODE02_SEED)
            observed_gain = auroc_corrected - auroc_orig

            null_gains = np.empty(N_RANDOM)
            for i in range(N_RANDOM):
                drop = RNG.choice(positives, size=11, replace=False)
                y_rand = judge.copy()
                y_rand[drop] = 0
                null_gains[i] = probe_auroc(X, y_rand, CODE02_SEED) - auroc_orig

            percentile = float((null_gains >= observed_gain).mean())
            key = f"L{li}_{comp}"
            results["cells"][key] = {
                "auroc_original_27pos": auroc_orig,
                "auroc_corrected_16pos": auroc_corrected,
                "observed_gain": observed_gain,
                "null_gain_mean": float(null_gains.mean()),
                "null_gain_sd": float(null_gains.std(ddof=1)),
                "percentile_of_observed_in_null": percentile,
            }
            gains_all.append(observed_gain)
            percentiles_all.append(percentile)
            print(f"{key}: orig={auroc_orig:.4f} corrected={auroc_corrected:.4f} "
                  f"gain={observed_gain:+.4f} | null mean={null_gains.mean():+.4f} "
                  f"sd={null_gains.std(ddof=1):.4f} | percentile={percentile:.3f}", flush=True)

    results["summary"] = {
        "gain_min": float(min(gains_all)), "gain_max": float(max(gains_all)),
        "percentile_min": float(min(percentiles_all)), "percentile_max": float(max(percentiles_all)),
    }
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")
    print(f"\nGain range across all layers/components: "
          f"[{results['summary']['gain_min']:+.4f}, {results['summary']['gain_max']:+.4f}]")
    print(f"Percentile range: [{results['summary']['percentile_min']:.3f}, "
          f"{results['summary']['percentile_max']:.3f}]")


if __name__ == "__main__":
    main()
