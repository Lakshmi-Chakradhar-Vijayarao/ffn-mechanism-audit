"""
Paper 1 -- P1.1 fix: compare the direction actually PATCHED in Section 4.4
(fit on the full 58-item train pool, kaggle_kernels/paper1-causal-patch-real-attn-direction/)
against the direction Section 4.3's gate evaluates (fit on the 47-item
direction-fit subset, kaggle_kernels/paper1-causal-patch-tier1-validated/,
re-derived exactly by code/54).

WHAT WAS WRONG
--------------
Section 4.3 validates a direction fit on 47 items. Section 4.4 patches a
direction fit on 58 items (the same 58-item train pool, minus the 11-item
carve-out that 4.3's kernel holds out). These are different vectors and were
never compared to each other before this script: the paper's central
syllogism ("the causal null is uninterpretable because the patched direction
never cleared a held-out gate") silently assumed they were close enough to
be the same object.

WHAT THIS SCRIPT DOES
----------------------
1. Reconstructs both direction estimates from the identical L8/L9 last-token
   activation cache (results/gpt2_lasttoken_L8L9.npz) and the identical
   seed-42 shuffle of results/gpt2_full_534_judge_labels.json used throughout
   this project (verified against code/54's own kernel-reproduction check).
2. Reports cosine similarity between the 47-fit and 58-fit direction at each
   of (L8, L9) x (FFN, Attn) -- 4 numbers.
3. Scores the 58-fit direction against every item NOT spent fitting it: the
   9 judge-correct items outside the 18-item positive fit pool, and the 467
   judge-hallucinated items outside the 40-item negative fit pool (exactly
   the causal test's own n=467 pool -- these were never used to estimate
   *this* direction either). Reports AUROC, exact two-sided Mann-Whitney p
   (same exact-null machinery as code/51/code/54), and where n_pos=9 sits in
   the MDE-AUROC table's logic.

No model calls: everything here consumes only the already-shipped npz cache
and JSON label file.
"""
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
CACHE_PATH = ROOT / "results" / "gpt2_lasttoken_L8L9.npz"
OUT_PATH = ROOT / "results" / "direction_fit47_vs_fit58_comparison.json"

LAYERS = (8, 9)
TRAIN_N_PER_CLASS = 40
SEED = 42
N_RESPLITS = 200


def exact_u_null(n_pos, n_neg):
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


def exact_two_sided_p(pmf, n_pos, n_neg, auroc_val):
    idx = int(round(auroc_val * n_pos * n_neg))
    lo = float(np.cumsum(pmf)[idx])
    hi = float(np.cumsum(pmf[::-1])[::-1][idx])
    return float(min(1.0, 2 * min(lo, hi)))


def auroc(labels, scores):
    pos, neg = scores[labels == 1], scores[labels == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def build_splits(labels, seed):
    """Reproduces, from scratch, the shuffle both
    kaggle_kernels/paper1-causal-patch-tier1-validated/ (4.3's gate kernel)
    and kaggle_kernels/paper1-causal-patch-real-attn-direction/ (4.4's
    causal-patching kernel) apply to the identical 534-item pool: same
    correct_idx/hall_idx construction, same np.random.default_rng(seed),
    same shuffle order (correct then hallucinated), same
    TRAIN_N_PER_CLASS=40 cap. Returns the 58-item pool split into its
    47-fit / 11-holdout partition (tier1 kernel) and its unsplit 58-item
    form (real-attn-direction kernel), plus what's left over from each."""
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

    train_correct_idx = correct_idx[:n_train_correct]   # 18 -- the 58-fit kernel's positive pool
    train_hall_idx = hall_idx[:n_train_hall]             # 40 -- the 58-fit kernel's negative pool

    # 4.3's gate kernel further carves a validity holdout out of this same 58-item pool
    n_val_correct = max(1, n_train_correct // 5)   # 3
    n_val_hall = max(1, n_train_hall // 5)         # 8
    fit47_pos = train_correct_idx[:-n_val_correct]  # 15
    fit47_neg = train_hall_idx[:-n_val_hall]        # 32
    fit47_idx = np.concatenate([fit47_pos, fit47_neg])              # 47

    fit58_idx = np.concatenate([train_correct_idx, train_hall_idx])  # 58

    # unused by the 58-fit direction at all -- genuinely held out from *both* directions
    unused_pos = correct_idx[n_train_correct:]   # 9
    unused_neg = hall_idx[n_train_hall:]         # 467 -- identical to the causal test's own n=467 pool

    return {
        "fit47_idx": fit47_idx, "fit58_idx": fit58_idx,
        "unused_pos": unused_pos, "unused_neg": unused_neg,
        "n_train_correct": int(n_train_correct), "n_train_hall": int(n_train_hall),
    }


def direction_from(vecs, labels, idx):
    lab = labels[idx]
    d = vecs[idx][lab == 1].mean(axis=0) - vecs[idx][lab == 0].mean(axis=0)
    n = np.linalg.norm(d)
    return d / n


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    y = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    z = np.load(CACHE_PATH)
    acts = {(l, s): z[f"L{l}_{s}"].astype(np.float64) for l in LAYERS for s in ("mlp", "attn")}

    splits = build_splits(y, SEED)
    print(f"58-fit pool: {splits['n_train_correct']} correct + {splits['n_train_hall']} hallucinated "
          f"= {splits['n_train_correct'] + splits['n_train_hall']}")
    print(f"held out from the 58-fit direction entirely: "
          f"{len(splits['unused_pos'])} correct, {len(splits['unused_neg'])} hallucinated")

    # MDE-AUROC for this cell's (n_pos, n_neg), same convention as code/51/Table tab:mde:
    # smallest *observable* AUROC value significant at one-sided alpha=0.05 under the exact null.
    n_pos0, n_neg0 = len(splits["unused_pos"]), len(splits["unused_neg"])
    pmf0 = exact_u_null(n_pos0, n_neg0)
    cdf_hi0 = np.cumsum(pmf0[::-1])[::-1]
    possible_u = np.arange(len(pmf0))
    possible_auroc = possible_u / (n_pos0 * n_neg0)
    mde_mask = cdf_hi0 <= 0.05
    mde_auroc = float(possible_auroc[mde_mask].min()) if mde_mask.any() else float("nan")
    print(f"MDE-AUROC at n_pos={n_pos0}, n_neg={n_neg0}, one-sided alpha=0.05: {mde_auroc:.4f}")

    results = {}
    for layer_idx in LAYERS:
        for component, sublayer in (("ffn", "mlp"), ("attn", "attn")):
            key = f"L{layer_idx}_{component}"
            X = acts[(layer_idx, sublayer)]

            d47 = direction_from(X, y, splits["fit47_idx"])
            d58 = direction_from(X, y, splits["fit58_idx"])
            cos = cosine(d47, d58)

            pos_idx, neg_idx = splits["unused_pos"], splits["unused_neg"]
            idx_all = np.concatenate([pos_idx, neg_idx])
            scores58 = X[idx_all] @ d58
            a58 = auroc(y[idx_all], scores58)

            n_pos, n_neg = len(pos_idx), len(neg_idx)
            pmf = exact_u_null(n_pos, n_neg)
            p_two_sided = exact_two_sided_p(pmf, n_pos, n_neg, a58)

            # resplit sweep: is the seed-42 draw (cosine and AUROC alike) typical or a
            # lucky/unlucky single draw, exactly the question §4.3 asks of its own
            # single 3:8 / 3:475 split
            cos_re, a58_re = [], []
            for s in range(N_RESPLITS):
                sp = build_splits(y, s)
                d47_s = direction_from(X, y, sp["fit47_idx"])
                d58_s = direction_from(X, y, sp["fit58_idx"])
                cos_re.append(cosine(d47_s, d58_s))
                idx_s = np.concatenate([sp["unused_pos"], sp["unused_neg"]])
                a58_re.append(auroc(y[idx_s], X[idx_s] @ d58_s))
            cos_re, a58_re = np.array(cos_re), np.array(a58_re)

            results[key] = {
                "cosine_47fit_vs_58fit": cos,
                "cosine_resplit_mean": float(cos_re.mean()),
                "cosine_resplit_sd": float(cos_re.std(ddof=1)),
                "fit58_heldout_auroc": a58,
                "fit58_heldout_n_pos": n_pos,
                "fit58_heldout_n_neg": n_neg,
                "fit58_heldout_exact_two_sided_p": p_two_sided,
                "fit58_heldout_auroc_resplit_mean": float(a58_re.mean()),
                "fit58_heldout_auroc_resplit_sd": float(a58_re.std(ddof=1)),
            }
            print(f"{key}: cos(47-fit, 58-fit) = {cos:+.4f} (resplit {cos_re.mean():+.4f}+-{cos_re.std(ddof=1):.4f}) | "
                  f"58-fit held-out AUROC ({n_pos}:{n_neg}) = {a58:.4f} (p={p_two_sided:.4f}, "
                  f"resplit {a58_re.mean():.4f}+-{a58_re.std(ddof=1):.4f})")

    out = {
        "note": "47-fit direction = Section 4.3's gate kernel (kaggle_kernels/paper1-causal-patch-tier1-validated). "
                "58-fit direction = Section 4.4's causal-patching kernel "
                "(kaggle_kernels/paper1-causal-patch-real-attn-direction). Both reconstructed from the identical "
                "seed-42 shuffle of the 534-item judge-labeled pool; held-out set for the 58-fit AUROC is every "
                "item neither direction ever used to fit anything (9 correct, 467 hallucinated -- the causal "
                "test's own n=467 pool).",
        "seed": SEED,
        "mde_auroc_n9_467_one_sided_alpha_05": mde_auroc,
        "cells": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
