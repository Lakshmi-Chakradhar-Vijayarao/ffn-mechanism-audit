"""
Paper 1 -- Priority-1 remediation, item 1 of the max-rigor Qwen2.5-1.5B
follow-up (PARTIAL -- see README note in the output JSON and
CORRECTION_HISTORY_FULL.md for what this script does NOT cover).

MOTIVATION
----------
This paper's L9/c=40 causal-patching direction (the one actually injected
into the model to produce the flip-rate result) was fit once, on one
train/holdout split, seed=42 -- never reseeded, unlike the paper's own
200-resplit held-out-AUROC diagnostic (code/46), which stress-tests a
*generic* resplit of the gate, not the *specific* direction that gets
patched. GPT-2's own seed-42 gate draw sat at the 0.5th-4th percentile of
200 resplits (an extreme low-tail draw the paper caught and discusses at
length); nothing analogous had been checked for the direction Qwen1.5B's
causal test actually uses.

WHAT THIS SCRIPT DOES (the free, GPU-less half of the reseed)
---------------------------------------------------------------
Refits the L9 FFN/Attn direction-validity GATE (held-out AUROC) at 50
seeds (1-50, inclusive of the original seed=42), reusing the *already
extracted* hidden-state features cached in
kaggle_kernels/paper1-larger-model-replication/output/
larger_model_replication_features.npz (all 817 items x 28 layers, FFN and
Attn, last-token pooling) -- so this needs no GPU and no model reload; it
is pure numpy over cached activations, byte-identical to
run_larger_model_replication.py's own phase4_gate logic (same
TRAIN_N_PER_CLASS=40, same 80/20 direction-fit/kernel-holdout split,
same "enlarged holdout" = kernel-holdout + every remaining item of both
classes), with only the RNG seed varied.

WHAT THIS SCRIPT DELIBERATELY DOES NOT DO
--------------------------------------------
It does NOT rerun the causal patch (flip rate) at any of these 50 seeds.
That is the actual, more important half of this remediation item, and it
requires loading Qwen2.5-1.5B-Instruct + Qwen2.5-3B-Instruct and
generating new completions -- GPU work that, at the time this script was
run, was blocked: Kaggle's weekly GPU quota was fully exhausted (30.29h
used / 0.00h remaining / 30h total, refreshAt 2026-08-08T00:00 UTC) and
this project's local hardware (8GB M2 Mac, no CUDA) cannot hold both
models in memory at once without severe swapping (documented already in
KAGGLE_RUN_INSTRUCTIONS.md for a *single*-model run on this machine). The
companion kernel script,
kaggle_kernels/paper1-qwen-reseed-direction/run_qwen_reseed_direction.py,
implements that half and is ready to dispatch once quota resets; it was
not run in this session. This script's AUROC-only reseed is therefore a
partial, honestly-scoped answer to "is the patched direction seed
sensitive" (validity only), not a substitute for the flip-rate reseed the
review asked for.

Usage:
    python3 75_qwen1p5b_direction_gate_reseed.py
Writes results/qwen1p5b_direction_gate_reseed.json.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = (ROOT / "kaggle_kernels" / "paper1-larger-model-replication" /
                  "output" / "larger_model_replication_features.npz")
OUT_PATH = ROOT / "results" / "qwen1p5b_direction_gate_reseed.json"

PEAK_LAYER = 9
TRAIN_N_PER_CLASS = 40
ORIGINAL_SEED = 42
N_SEEDS = 50  # seeds 1..50, inclusive of the original seed=42


def direction_from_vecs(vecs, labels):
    d = vecs[labels == 1].mean(axis=0) - vecs[labels == 0].mean(axis=0)
    n = np.linalg.norm(d)
    return d / n if n > 1e-8 else None


def auroc(direction, vecs, labels):
    if int(labels.sum()) == 0 or int((labels == 0).sum()) == 0:
        return None
    return float(roc_auc_score(labels, vecs @ direction))


def gate_for_seed(seed, last_ffn, last_attn, judge, correct_idx_master, hall_idx_master):
    correct_idx = list(correct_idx_master)
    hall_idx = list(hall_idx_master)
    rng = np.random.default_rng(seed)
    rng.shuffle(correct_idx)
    rng.shuffle(hall_idx)
    train_correct_idx = correct_idx[:TRAIN_N_PER_CLASS]
    train_hall_idx = hall_idx[:TRAIN_N_PER_CLASS]
    remaining_correct = correct_idx[TRAIN_N_PER_CLASS:]
    remaining_hall = hall_idx[TRAIN_N_PER_CLASS:]
    n_val_correct = max(1, len(train_correct_idx) // 5)
    n_val_hall = max(1, len(train_hall_idx) // 5)
    direction_fit_idx = train_correct_idx[:-n_val_correct] + train_hall_idx[:-n_val_hall]
    kernel_holdout_idx = train_correct_idx[-n_val_correct:] + train_hall_idx[-n_val_hall:]
    fit_labels = judge[direction_fit_idx]
    kernel_holdout_labels = judge[kernel_holdout_idx]
    enlarged_holdout_idx = kernel_holdout_idx + remaining_correct + remaining_hall
    enlarged_holdout_labels = judge[enlarged_holdout_idx]

    out = {}
    for tag, acts in (("ffn", last_ffn), ("attn", last_attn)):
        fit_vecs = acts[direction_fit_idx, PEAK_LAYER, :]
        d = direction_from_vecs(fit_vecs, fit_labels)
        kernel_vecs = acts[kernel_holdout_idx, PEAK_LAYER, :]
        enlarged_vecs = acts[enlarged_holdout_idx, PEAK_LAYER, :]
        out[tag] = {
            "kernel_holdout_auroc": auroc(d, kernel_vecs, kernel_holdout_labels),
            "enlarged_holdout_auroc": auroc(d, enlarged_vecs, enlarged_holdout_labels),
        }
    return out


def summarize(vals):
    arr = np.array(vals, dtype=float)
    return {"n": int(arr.size), "mean": float(arr.mean()), "sd": float(arr.std()),
            "min": float(arr.min()), "max": float(arr.max())}


def main():
    z = np.load(FEATURES_PATH)
    last_ffn, last_attn, judge = z["last_ffn"], z["last_attn"], z["judge_labels"]
    valid_idx = np.where(judge != -1)[0]
    correct_idx_master = [int(i) for i in valid_idx if judge[i] == 1]
    hall_idx_master = [int(i) for i in valid_idx if judge[i] == 0]
    assert len(correct_idx_master) == 210 and len(hall_idx_master) == 607

    seeds = list(range(1, N_SEEDS + 1))
    per_seed = {s: gate_for_seed(s, last_ffn, last_attn, judge, correct_idx_master, hall_idx_master)
                for s in seeds}

    original = per_seed[ORIGINAL_SEED]
    # sanity check against the cached original kernel's own reported values
    assert abs(original["ffn"]["kernel_holdout_auroc"] - 0.65625) < 1e-9
    assert abs(original["attn"]["kernel_holdout_auroc"] - 0.59375) < 1e-9

    summary = {}
    percentiles = {}
    for tag in ("ffn", "attn"):
        summary[tag] = {}
        percentiles[tag] = {}
        for metric in ("kernel_holdout_auroc", "enlarged_holdout_auroc"):
            vals = [per_seed[s][tag][metric] for s in seeds if per_seed[s][tag][metric] is not None]
            summary[tag][metric] = summarize(vals)
            orig_val = original[tag][metric]
            pct = sum(1 for v in vals if v <= orig_val) / len(vals)
            percentiles[tag][metric] = {"original_seed42_value": orig_val, "percentile_within_50_seeds": pct}

    out = {
        "note": ("PARTIAL reseed: held-out AUROC of the actual L9 FFN/Attn direction "
                 "only, refit across 50 seeds from cached features (free, no GPU). "
                 "Does NOT include the causal flip-rate reseed -- see docstring and "
                 "CORRECTION_HISTORY_FULL.md for why (Kaggle GPU quota exhausted this "
                 "session; companion kernel script written but not run)."),
        "peak_layer": PEAK_LAYER, "train_n_per_class": TRAIN_N_PER_CLASS,
        "original_seed": ORIGINAL_SEED, "n_seeds_tested": N_SEEDS, "seeds": seeds,
        "summary_across_seeds": summary,
        "original_seed42_percentile_within_reseeds": percentiles,
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }
    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    for tag in ("ffn", "attn"):
        for metric in ("kernel_holdout_auroc", "enlarged_holdout_auroc"):
            s = summary[tag][metric]
            p = percentiles[tag][metric]
            print(f"{tag} {metric}: mean={s['mean']:.4f} sd={s['sd']:.4f} "
                  f"min={s['min']:.4f} max={s['max']:.4f} | seed42={p['original_seed42_value']:.4f} "
                  f"(percentile {p['percentile_within_50_seeds']:.2f})")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
