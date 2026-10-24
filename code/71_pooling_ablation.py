"""
Paper 1 -- Item 8 of the maximum-rigor remediation pass: mean-pooled vs.
last-token-pooled activations at L8/L9.

MOTIVATION
----------
Every passive-probe AUROC in this paper's main text (§crossarch,
§foldseed) uses MEAN-pooled prompt-only activations (code/02's
extract_components: `t[0].mean(dim=0)`); every direction-fit/gate/causal-
patch result (§gate, §causal) uses LAST-TOKEN prompt-only activations
(the tier1-validated kernel's extract_last_token: `t[0, -1, :]`). These
are two different feature representations of the same forward pass, used
for two different purposes, and this paper has never directly compared
them at the same layer under the same label -- a reader could reasonably
ask whether the passive-probe AUROCs would look different under the
pooling convention the causal section actually uses to fit its direction,
or vice versa.

This script reruns the identical 5-fold logistic-regression AUROC probe
(code/02's exact protocol, mean over 6 fold seeds 0-5 to damp the
fold-seed sensitivity this paper's own §foldseed documents) at L8 and L9,
FFN and Attention, under BOTH the Jaccard and judge label, comparing
mean-pooled (results/gpt2_meanpool.npz) against last-token-pooled
(results/gpt2_lasttoken_L8L9.npz) features. No new model inference: both
caches already exist.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "pooling_ablation.json"
LAYERS = (8, 9)
FOLD_SEEDS = list(range(6))  # matches code/49's convention: mean over seeds 0-5


def probe_auroc(X, y, seed, n_splits=5):
    actual = max(2, min(n_splits, int(y.sum()), int((y == 0).sum())))
    probe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0))])
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    cv = cross_validate(probe, X, y, cv=skf,
                        scoring={"auroc": make_scorer(roc_auc_score, response_method="predict_proba")})
    return float(cv["test_auroc"].mean())


def mean_over_seeds(X, y):
    vals = [probe_auroc(X, y, s) for s in FOLD_SEEDS]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), vals


def main():
    mp = np.load(ROOT / "results" / "gpt2_meanpool.npz")
    lt = np.load(ROOT / "results" / "gpt2_lasttoken_L8L9.npz")
    jaccard_y_mp = mp["labels"]
    jl = json.load(open(ROOT / "results" / "gpt2_full_534_judge_labels.json"))
    judge_y = np.array(jl["judge_labels"])

    assert mp["ffn"].shape[0] == 534 and lt["L8_mlp"].shape[0] == 534

    out = {"layers": list(LAYERS), "fold_seeds": FOLD_SEEDS, "results": {}}
    for layer in LAYERS:
        for comp_name, mp_key, lt_key in (("ffn", "ffn", "mlp"), ("attn", "attn", "attn")):
            mean_pooled_full = mp[mp_key][:, layer, :]
            last_token_full = lt[f"L{layer}_{lt_key}"]

            for label_name, y_raw in (("jaccard", jaccard_y_mp), ("judge", judge_y)):
                valid = y_raw != -1
                y = y_raw[valid]
                if int(y.sum()) < 2 or int((y == 0).sum()) < 2:
                    continue
                key = f"L{layer}_{comp_name}_{label_name}"

                mean_pooled_mean, mean_pooled_sd, mean_pooled_vals = mean_over_seeds(mean_pooled_full[valid], y)
                last_token_mean, last_token_sd, last_token_vals = mean_over_seeds(last_token_full[valid], y)

                out["results"][key] = {
                    "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                    "mean_pooled": {"mean": mean_pooled_mean, "sd": mean_pooled_sd, "per_seed": mean_pooled_vals},
                    "last_token": {"mean": last_token_mean, "sd": last_token_sd, "per_seed": last_token_vals},
                    "delta_lasttoken_minus_meanpooled": last_token_mean - mean_pooled_mean,
                }
                print(f"{key} (n+={int(y.sum())}): mean-pooled {mean_pooled_mean:.4f}+/-{mean_pooled_sd:.4f} | "
                      f"last-token {last_token_mean:.4f}+/-{last_token_sd:.4f} | "
                      f"delta {last_token_mean - mean_pooled_mean:+.4f}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
