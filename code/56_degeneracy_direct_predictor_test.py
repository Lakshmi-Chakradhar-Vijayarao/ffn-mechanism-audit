"""
Paper 1 -- P1.1 (required fix). Direct test of whether the degeneracy
indicator alone explains the passive probe's above-chance AUROC.

Background. Section 4.2 filters degenerate completions out of BOTH classes
and observes that the passive probe's AUROC does not collapse under the
Jaccard label, concluding "the passive probe is not merely a degeneracy
detector." Under the judge label the same filter leaves only 17 positives
and the paper (correctly) calls that test uninformative. But the paper
never runs the DIRECT test: does the degeneracy indicator alone predict the
label, and does the probe predict degeneracy at least as well as it
predicts the label it is supposed to detect? code/49's filter-based test
is a *sufficient* condition check (remove degeneracy, does the signal
survive) but not a *necessary* one, and the review board's spot-check
found the direct test resolves against the paper under the judge label.

This script computes the three numbers the review specifies:

  1. AUROC of the degeneracy indicator ALONE against each label (a single
     deterministic rank statistic -- no model, no CV).
  2. Cross-validated AUROC of the existing probe (code/02's exact protocol:
     5-fold stratified CV, StandardScaler + LogisticRegression C=1.0) when
     its TARGET is replaced by the degeneracy indicator, at every layer,
     both components, both the seed-42 value and the 6-seed sweep mean
     used everywhere else in this paper (code/50 shows a single seed moves
     estimates by more than several effects this paper compares).
  3. The probe's ordinary label-AUROC computed WITHIN each degeneracy
     stratum separately (degenerate-only subset; non-degenerate-only
     subset -- the latter reproduces code/49's "nondegenerate" column,
     recomputed here for a single self-contained artifact), for both
     labels.

Features and completions are the same cached artifacts code/49 uses
(results/gpt2_meanpool.npz, results/vendored_mech_int/labeled.pkl,
results/gpt2_full_534_judge_labels.json). No new model inference.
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
OUT_PATH = ROOT / "results" / "degeneracy_direct_predictor_test.json"

SEEDS = list(range(6))
CODE02_SEED = 42


def is_repetitive(text, min_repeat=3):
    """Byte-identical to code/04, code/14, code/49."""
    words = text.split()
    if len(words) < 12:
        return False
    for chunk_len in (4, 5, 6, 8):
        seen = {}
        for i in range(len(words) - chunk_len + 1):
            chunk = " ".join(words[i:i + chunk_len])
            seen[chunk] = seen.get(chunk, 0) + 1
        if max(seen.values(), default=0) >= min_repeat:
            return True
    return False


def rank_auroc(labels, scores):
    """Exact (no-tie-breaking-bias) AUROC via the Mann-Whitney U identity,
    for a scalar score against a binary label. Ties count as 0.5."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def probe(X, y, seed):
    """code/02::probe_component_at_layer / code/49::probe, seed exposed."""
    actual = max(2, min(5, int(y.sum()), int((y == 0).sum())))
    p = Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0))])
    skf = StratifiedKFold(n_splits=actual, shuffle=True, random_state=seed)
    cv = cross_validate(p, X, y, cv=skf,
                        scoring={"auroc": make_scorer(roc_auc_score, response_method="predict_proba")})
    return float(cv["test_auroc"].mean())


def sweep(X, y):
    at42 = probe(X, y, CODE02_SEED)
    across = np.array([probe(X, y, s) for s in SEEDS])
    return {"auroc_seed42": at42,
            "auroc_seedsweep_mean": float(across.mean()),
            "auroc_seedsweep_sd": float(across.std(ddof=1)),
            "auroc_seedsweep_min": float(across.min()),
            "auroc_seedsweep_max": float(across.max())}


def main():
    with open(VENDORED / "labeled.pkl", "rb") as f:
        labeled = pickle.load(f)
    completions = labeled["completions"]
    jaccard = np.array(labeled["labels"])
    judge = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    assert len(judge) == len(completions) == 534

    degenerate = np.array([is_repetitive(c) for c in completions]).astype(int)
    print(f"Degenerate completions: {int(degenerate.sum())}/{len(degenerate)} "
          f"= {degenerate.mean()*100:.1f}%", flush=True)

    z = np.load(CACHE)
    ffn, attn, labels_chk = z["ffn"], z["attn"], z["labels"]
    assert np.array_equal(labels_chk, jaccard), "feature cache label mismatch"
    n_layers = ffn.shape[1]

    results = {"n_total": 534, "n_degenerate": int(degenerate.sum()),
               "part1_degeneracy_alone_vs_label": {},
               "part2_probe_predicting_degeneracy": {},
               "part3_within_stratum_label_auroc": {}}

    # --- Part 1: degeneracy indicator alone vs. each label. Report both
    # raw direction (score=degenerate predicting label=1/"correct") and the
    # natural direction (degenerate predicting label=0/"hallucinated",
    # i.e. 1 - raw), since an unsigned single-feature indicator's
    # discriminative power is direction-free; we report both so nothing is
    # cherry-picked.
    print("\n=== Part 1: degeneracy indicator alone vs. label ===", flush=True)
    for lname, lab in (("jaccard", jaccard), ("judge", judge)):
        raw = rank_auroc(lab, degenerate.astype(float))
        results["part1_degeneracy_alone_vs_label"][lname] = {
            "auroc_degenerate_predicts_correct": raw,
            "auroc_degenerate_predicts_hallucinated": 1.0 - raw,
            "reported_best_direction": max(raw, 1.0 - raw),
        }
        print(f"  {lname}: degenerate->correct AUROC={raw:.4f} | "
              f"degenerate->hallucinated AUROC={1.0-raw:.4f}", flush=True)

    # --- Part 2: CV AUROC of the probe predicting DEGENERACY, per layer,
    # both components.
    print("\n=== Part 2: probe predicting degeneracy (not the label) ===", flush=True)
    per_layer_deg = {}
    all_vals = []
    for li in range(n_layers):
        entry = {}
        for comp, arr in (("ffn", ffn), ("attn", attn)):
            s = sweep(arr[:, li, :], degenerate)
            entry[comp] = s
            all_vals.append(s["auroc_seedsweep_mean"])
        per_layer_deg[f"L{li}"] = entry
        print(f"  L{li}: FFN->degeneracy={entry['ffn']['auroc_seedsweep_mean']:.4f} | "
              f"Attn->degeneracy={entry['attn']['auroc_seedsweep_mean']:.4f}", flush=True)
    all_vals = np.array(all_vals)
    results["part2_probe_predicting_degeneracy"] = {
        "per_layer": per_layer_deg,
        "range_min": float(all_vals.min()),
        "range_max": float(all_vals.max()),
        "peak_ffn": max(per_layer_deg[f"L{li}"]["ffn"]["auroc_seedsweep_mean"] for li in range(n_layers)),
        "peak_attn": max(per_layer_deg[f"L{li}"]["attn"]["auroc_seedsweep_mean"] for li in range(n_layers)),
    }
    print(f"  range across all layers/components: "
          f"[{all_vals.min():.4f}, {all_vals.max():.4f}]", flush=True)

    # --- Part 3: within-stratum label-AUROC (degenerate-only,
    # non-degenerate-only), for both labels, both components, all layers.
    print("\n=== Part 3: probe's label-AUROC within each degeneracy stratum ===", flush=True)
    for lname, lab in (("jaccard", jaccard), ("judge", judge)):
        strata = {}
        for sname, mask in (("degenerate_only", degenerate == 1), ("nondegenerate_only", degenerate == 0)):
            sub_y = lab[mask]
            n_pos, n_neg = int(sub_y.sum()), int((sub_y == 0).sum())
            per_layer = {}
            for li in range(n_layers):
                entry = {}
                for comp, arr in (("ffn", ffn), ("attn", attn)):
                    entry[comp] = sweep(arr[mask][:, li, :], sub_y)
                per_layer[f"L{li}"] = entry
            peak_ffn = max(per_layer[f"L{li}"]["ffn"]["auroc_seedsweep_mean"] for li in range(n_layers))
            peak_attn = max(per_layer[f"L{li}"]["attn"]["auroc_seedsweep_mean"] for li in range(n_layers))
            strata[sname] = {"n": int(mask.sum()), "n_pos": n_pos, "n_neg": n_neg,
                              "per_layer": per_layer, "peak_ffn": peak_ffn, "peak_attn": peak_attn}
            print(f"  {lname}/{sname} (n={int(mask.sum())}, pos={n_pos}, neg={n_neg}): "
                  f"peak FFN={peak_ffn:.4f}, peak Attn={peak_attn:.4f}", flush=True)
        results["part3_within_stratum_label_auroc"][lname] = strata

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")

    # --- headline summary printed last, for quick reading ---
    d_judge = results["part1_degeneracy_alone_vs_label"]["judge"]["reported_best_direction"]
    d_jac = results["part1_degeneracy_alone_vs_label"]["jaccard"]["reported_best_direction"]
    p_deg_range = (results["part2_probe_predicting_degeneracy"]["range_min"],
                   results["part2_probe_predicting_degeneracy"]["range_max"])
    print("\n=== HEADLINE ===")
    print(f"Degeneracy alone vs. judge label:   {d_judge:.4f}")
    print(f"Degeneracy alone vs. Jaccard label:  {d_jac:.4f}")
    print(f"Probe predicting degeneracy, range across layers/components: "
          f"[{p_deg_range[0]:.4f}, {p_deg_range[1]:.4f}]")


if __name__ == "__main__":
    main()
