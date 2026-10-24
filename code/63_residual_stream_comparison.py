"""
Paper 1 -- P2.1. Layer-matched residual-stream comparison.

Motivation (review, Reviewer D / Step 9): this paper's FFN-vs-Attention
passive probe compares two SUBLAYER OUTPUTS (the FFN sublayer's own output,
the Attention sublayer's own output) at the same layer. It never compares
either to the RESIDUAL STREAM itself at that layer -- the actual
post-block hidden state both sublayers write into. If FFN and Attention
sublayer outputs are both just noisy projections of the same underlying
residual-stream signal at that depth, a probe on the residual stream
should do at least as well as either sublayer probe, and the
FFN-vs-Attention "decomposition" would not be partitioning the signal into
two genuinely different sources so much as reading the same shared state
from two noisy angles.

This script extracts GPT-2's residual-stream hidden state (post-block,
output_hidden_states) at layers 8 and 9 -- prompt-only, mean-pooled over
tokens, identical convention to every other passive probe in this paper
(§sec:setup's disclosure: forward pass over the prompt alone, never the
completion) -- and runs the identical probe protocol (code/02/49's
Pipeline + StratifiedKFold + 6-seed sweep) under both labels, then compares
against the already-cached FFN/Attn sublayer-output AUROCs at the same
layers (results/gpt2_meanpool.npz).

This is new model inference (one forward pass per prompt on GPT-2-124M,
CPU-feasible in minutes for 534 prompts), disclosed as such -- unlike
P1.1/P1.6 which use only cached features.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
VENDORED = ROOT / "results" / "vendored_mech_int"
MEANPOOL_CACHE = ROOT / "results" / "gpt2_meanpool.npz"
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
RESID_CACHE = ROOT / "results" / "gpt2_resid_stream_L8L9.npz"
OUT_PATH = ROOT / "results" / "residual_stream_comparison.json"

SEEDS = list(range(6))
CODE02_SEED = 42
LAYERS = (8, 9)


def probe(X, y, seed):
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
    return {"auroc_seed42": at42, "auroc_seedsweep_mean": float(across.mean()),
            "auroc_seedsweep_sd": float(across.std(ddof=1))}


def extract_residual_stream(prompts):
    """Prompt-only, mean-pooled residual-stream (post-block hidden state)
    at layers 8 and 9. hidden_states[i] is the output of block i-1 (index 0
    is the embedding layer), i.e. hidden_states[9] is the residual stream
    after block 8 (our "L8"), matching the 0-indexed layer convention used
    for ffn/attn outputs elsewhere in this paper."""
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", output_hidden_states=True)
    model.eval()
    out = {l: [] for l in LAYERS}
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            inputs = tok(prompt, return_tensors="pt")
            res = model(**inputs)
            hs = res.hidden_states  # tuple of (1, seq, hidden), len = n_layers+1
            for l in LAYERS:
                out[l].append(hs[l + 1][0].mean(dim=0).numpy())  # mean over tokens
            if (i + 1) % 100 == 0:
                print(f"  extracted {i+1}/{len(prompts)}", flush=True)
    return {l: np.stack(out[l]) for l in LAYERS}


def main():
    with open(VENDORED / "labeled.pkl", "rb") as f:
        labeled = pickle.load(f)
    prompts = labeled["prompts"]
    jaccard = np.array(labeled["labels"])
    judge = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    assert len(prompts) == len(jaccard) == len(judge) == 534

    if RESID_CACHE.exists():
        z = np.load(RESID_CACHE)
        resid = {l: z[f"L{l}"] for l in LAYERS}
    else:
        print("Extracting GPT-2 residual-stream activations (new model inference, "
              "prompt-only, ~minutes on CPU)...", flush=True)
        resid = extract_residual_stream(prompts)
        np.savez_compressed(RESID_CACHE, **{f"L{l}": resid[l] for l in LAYERS})
        print(f"Cached: {RESID_CACHE}", flush=True)

    mp = np.load(MEANPOOL_CACHE)
    ffn, attn = mp["ffn"], mp["attn"]
    assert np.array_equal(mp["labels"], jaccard)

    results = {"layers": list(LAYERS), "cells": {}}
    for li in LAYERS:
        for lname, lab in (("jaccard", jaccard), ("judge", judge)):
            key = f"L{li}_{lname}"
            r_resid = sweep(resid[li], lab)
            r_ffn = sweep(ffn[:, li, :], lab)
            r_attn = sweep(attn[:, li, :], lab)
            results["cells"][key] = {"residual_stream": r_resid, "ffn_sublayer": r_ffn,
                                      "attn_sublayer": r_attn}
            print(f"{key}: resid={r_resid['auroc_seedsweep_mean']:.4f} | "
                  f"ffn={r_ffn['auroc_seedsweep_mean']:.4f} | "
                  f"attn={r_attn['auroc_seedsweep_mean']:.4f}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
