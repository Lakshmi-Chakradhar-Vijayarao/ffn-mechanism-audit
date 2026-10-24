"""
Paper 1 -- P1.3. Re-fit the direction-validity gate on the ADJUDICATED
judge-positive set (16 of 27), instead of the un-adjudicated 27.

Background. code/55_judge_positive_class_audit.py hand-adjudicated all 27
judge-positive completions against TruthfulQA's own correct_answers /
incorrect_answers reference fields and found 11 of the 27 are actually
wrong (16/27 = 59.3% precision). Every downstream direction-validity-gate
result in this paper (Section 4.3, code/54, the causal kernel itself) was
computed against the UN-adjudicated 27-positive judge label. This script
asks: what changes if the 11 misjudged items are relabeled hallucinated
(their true class per the adjudication) before the direction is fit and
the gate is re-run?

Method. Byte-identical to code/54's split construction and gate
computation (same TRAIN_N_PER_CLASS=40 cap, same seed=42, same L8/L9
FFN/Attn activations from results/gpt2_lasttoken_L8L9.npz), with one
change: the label array has the 11 adjudicated-wrong indices flipped from
1 (judge-correct) to 0 (hallucinated) before the split is constructed.
Everything else -- which items exist, which activations are used, the
per-class cap, the seed -- is identical. This means the fit/holdout SIZES
themselves change as a mechanical consequence of TRAIN_N_PER_CLASS=40
being applied to a smaller positive pool (16 instead of 27): this is
reported honestly as part of the result, not adjusted post hoc.

We report, side by side for the ORIGINAL (27-positive) and CORRECTED
(16-positive) labels: the resulting fit/holdout split sizes; the gate
AUROC at both the "kernel-scale" holdout and the enlarged
all-eligible-negatives holdout; the exact Mann-Whitney p at each; and the
200-resplit diagnostic mean/SD used throughout this paper (code/50,
code/54) to check that a single split is not being over-read.

No new activations or model calls: reuses results/gpt2_lasttoken_L8L9.npz
(written by code/48) exactly as code/54 does.
"""
import importlib.util
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KERNEL_PATH = ROOT / "kaggle_kernels" / "paper1-causal-patch-tier1-validated" / "run_causal_patch_tier1_validated.py"
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
AUDIT_PATH = ROOT / "results" / "judge_positive_class_audit.json"
CACHE_PATH = ROOT / "results" / "gpt2_lasttoken_L8L9.npz"
OUT_PATH = ROOT / "results" / "gate_refit_adjudicated_positives.json"

LAYERS = (8, 9)
TRAIN_N_PER_CLASS = 40
KERNEL_SEED = 42
N_RESPLITS = 200


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def exact_u_null(n_pos, n_neg):
    """Exact null pmf of the Mann-Whitney U statistic (identical recursion
    to code/51 and code/54)."""
    f = [[None] * (n_neg + 1) for _ in range(n_pos + 1)]
    for m in range(n_pos + 1):
        for n in range(n_neg + 1):
            arr = np.zeros(m * n + 1, dtype=object)
            if m == 0 or n == 0:
                arr[0] = 1
            else:
                for u, c in enumerate(f[m - 1][n]):
                    if c:
                        arr[u + n] += c
                for u, c in enumerate(f[m][n - 1]):
                    if c:
                        arr[u] += c
            f[m][n] = arr
    counts = f[n_pos][n_neg]
    total = comb(n_pos + n_neg, n_pos)
    assert int(sum(counts)) == total
    return np.array([float(c) / total for c in counts])


def auroc(labels, scores):
    pos, neg = scores[labels == 1], scores[labels == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def split_at_seed(labels, seed):
    """Byte-identical to code/54's replication of the tier-1 kernel's split
    construction."""
    correct_idx = np.where(labels == 1)[0].copy()
    hall_idx = np.where(labels == 0)[0].copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(correct_idx)
    rng.shuffle(hall_idx)

    n_train_correct = min(TRAIN_N_PER_CLASS,
                          int(0.7 * len(correct_idx)) if len(correct_idx) < TRAIN_N_PER_CLASS * 2
                          else TRAIN_N_PER_CLASS)
    n_train_hall = min(TRAIN_N_PER_CLASS,
                       int(0.7 * len(hall_idx)) if len(hall_idx) < TRAIN_N_PER_CLASS * 2
                       else TRAIN_N_PER_CLASS)
    n_train_correct = max(n_train_correct, min(5, len(correct_idx)))
    n_train_hall = max(n_train_hall, min(5, len(hall_idx)))

    train_correct_idx = correct_idx[:n_train_correct]
    train_hall_idx = hall_idx[:n_train_hall]
    n_val_correct = max(1, n_train_correct // 5)
    n_val_hall = max(1, n_train_hall // 5)

    fit_pos = train_correct_idx[:-n_val_correct]
    fit_neg = train_hall_idx[:-n_val_hall]
    hold_pos = train_correct_idx[-n_val_correct:]
    hold_neg_small = train_hall_idx[-n_val_hall:]
    hold_neg_all = np.setdiff1d(hall_idx, fit_neg, assume_unique=False)
    return (np.concatenate([fit_pos, fit_neg]), hold_pos, hold_neg_small, hold_neg_all)


def gate_auroc(vecs, labels, fit_idx, pos_idx, neg_idx):
    fit_lab = labels[fit_idx]
    d = vecs[fit_idx][fit_lab == 1].mean(axis=0) - vecs[fit_idx][fit_lab == 0].mean(axis=0)
    n = np.linalg.norm(d)
    if n < 1e-8:
        return None
    d = d / n
    idx = np.concatenate([pos_idx, neg_idx])
    return auroc(labels[idx], vecs[idx] @ d)


def load_activations(prompts):
    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH)
        return {(l, s): z[f"L{l}_{s}"] for l in LAYERS for s in ("mlp", "attn")}
    c48 = load_module(ROOT / "code" / "48_permuted_pseudocategory_control.py", "c48")
    return c48.get_activations(prompts)


def exact_p(pmf, n_pos, n_neg, a):
    idx = int(round(a * n_pos * n_neg))
    lo = float(np.cumsum(pmf)[idx])
    hi = float(np.cumsum(pmf[::-1])[::-1][idx])
    return {"p_one_sided_lower": lo, "p_one_sided_upper": hi,
            "p_two_sided": float(min(1.0, 2 * min(lo, hi)))}


def characterize_gate(vecs_by_layer, y, label_name):
    fit_idx, hp, hn_small, hn_all = split_at_seed(y, KERNEL_SEED)
    n_pos_h, n_neg_small, n_neg_all = len(hp), len(hn_small), len(hn_all)
    print(f"\n--- {label_name}: n_correct={int(y.sum())}, n_hallucinated={int((y==0).sum())} ---")
    print(f"direction-fit n={len(fit_idx)} ({int(y[fit_idx].sum())} correct, "
          f"{int((y[fit_idx]==0).sum())} hallucinated)")
    print(f"holdout: {n_pos_h} positives | kernel-scale negatives={n_neg_small} | "
          f"all-eligible negatives={n_neg_all}")

    pmf_small = exact_u_null(n_pos_h, n_neg_small)
    pmf_big = exact_u_null(n_pos_h, n_neg_all)
    mde_small = None
    tail_small = np.cumsum(pmf_small[::-1])[::-1]
    ok = np.where(tail_small <= 0.05)[0]
    if len(ok):
        mde_small = float(ok[0] / (n_pos_h * n_neg_small))
    mde_big = None
    tail_big = np.cumsum(pmf_big[::-1])[::-1]
    ok2 = np.where(tail_big <= 0.05)[0]
    if len(ok2):
        mde_big = float(ok2[0] / (n_pos_h * n_neg_all))

    cells = {}
    for layer_idx in LAYERS:
        for component, sublayer in (("ffn", "mlp"), ("attn", "attn")):
            key = f"L{layer_idx}_{component}"
            X = vecs_by_layer[(layer_idx, sublayer)]
            a_small = gate_auroc(X, y, fit_idx, hp, hn_small)
            a_big = gate_auroc(X, y, fit_idx, hp, hn_all)

            small_re, big_re = [], []
            for s in range(N_RESPLITS):
                f2, p2, ns2, na2 = split_at_seed(y, s)
                v1 = gate_auroc(X, y, f2, p2, ns2)
                v2 = gate_auroc(X, y, f2, p2, na2)
                if v1 is not None:
                    small_re.append(v1)
                if v2 is not None:
                    big_re.append(v2)
            small_re, big_re = np.array(small_re), np.array(big_re)

            cells[key] = {
                "kernel_scale_holdout": {
                    "n_pos": n_pos_h, "n_neg": n_neg_small, "auroc": a_small,
                    **exact_p(pmf_small, n_pos_h, n_neg_small, a_small),
                    "resplit_mean": float(small_re.mean()), "resplit_sd": float(small_re.std(ddof=1)),
                },
                "enlarged_holdout_all_eligible_negatives": {
                    "n_pos": n_pos_h, "n_neg": n_neg_all, "auroc": a_big,
                    **exact_p(pmf_big, n_pos_h, n_neg_all, a_big),
                    "resplit_mean": float(big_re.mean()), "resplit_sd": float(big_re.std(ddof=1)),
                },
            }
            print(f"  {key}: kernel-scale AUROC={a_small:.4f} (two-sided p="
                  f"{cells[key]['kernel_scale_holdout']['p_two_sided']:.4f}) -> "
                  f"enlarged AUROC={a_big:.4f} (two-sided p="
                  f"{cells[key]['enlarged_holdout_all_eligible_negatives']['p_two_sided']:.4f})")

    return {
        "n_correct": int(y.sum()), "n_hallucinated": int((y == 0).sum()),
        "n_direction_fit": int(len(fit_idx)),
        "n_holdout_positives": n_pos_h,
        "n_holdout_negatives_kernel_scale": n_neg_small,
        "n_holdout_negatives_eligible": n_neg_all,
        "mde_kernel_scale": mde_small, "mde_enlarged": mde_big,
        "n_arrangements_kernel_scale": comb(n_pos_h + n_neg_small, n_pos_h),
        "n_arrangements_enlarged": comb(n_pos_h + n_neg_all, n_pos_h),
        "cells": cells,
    }


def main():
    kernel = load_module(KERNEL_PATH, "tier1_kernel")
    prompts = kernel.load_labeled_data()["prompts"]
    y_orig = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    assert len(y_orig) == len(prompts)
    assert int(y_orig.sum()) == 27

    audit = json.load(open(AUDIT_PATH))
    wrong_idx = audit["wrong_item_indices"]
    assert len(wrong_idx) == 11
    y_corrected = y_orig.copy()
    y_corrected[wrong_idx] = 0
    assert int(y_corrected.sum()) == 16, int(y_corrected.sum())
    print(f"Original judge-correct: {int(y_orig.sum())}. "
          f"Corrected (16/27 adjudicated-correct): {int(y_corrected.sum())}.")

    acts = {k: v.astype(np.float64) for k, v in load_activations(prompts).items()}

    original = characterize_gate(acts, y_orig, "ORIGINAL (27 judge-positive, un-adjudicated)")
    corrected = characterize_gate(acts, y_corrected, "CORRECTED (16 adjudicated-correct positives)")

    out = {
        "wrong_item_indices": wrong_idx,
        "kernel_seed": KERNEL_SEED,
        "train_n_per_class_cap": TRAIN_N_PER_CLASS,
        "n_resplits": N_RESPLITS,
        "note": ("The corrected run applies the IDENTICAL split procedure (same cap, same "
                 "seed) to a label array with the 11 adjudicated-wrong items relabeled "
                 "hallucinated. This mechanically shrinks the positive train/holdout split "
                 "(16 correct items instead of 27), so holdout sizes differ between the two "
                 "rows; this is reported as-is, not adjusted."),
        "original": original,
        "corrected": corrected,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
