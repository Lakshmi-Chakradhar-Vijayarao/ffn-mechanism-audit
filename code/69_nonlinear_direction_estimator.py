"""
Paper 1 -- Item 6 of the maximum-rigor remediation pass: add one non-linear
direction estimator to code/44's comparison.

MOTIVATION
----------
code/44 checks whether an alternative LINEAR direction estimator (logistic-
regression weights, Fisher LDA) does any better than difference-of-means at
the paper's own held-out validity gate; all three fail to clear chance.
Checklist item 8 asks "does an alternative direction-estimation method
change the conclusion" -- so far every method tried is still linear. This
script adds a genuinely non-linear estimator: a small MLP classifier's
input-gradient direction (vanilla-gradient saliency, evaluated at the
class-conditional mean of the direction-fit set), so the comparison covers
a qualitatively different function class, not just a different linear
weighting.

WHY AN MLP GRADIENT, NOT KERNEL-LDA
------------------------------------
Kernel LDA's discriminant lives in an implicit high-dimensional feature
space and has no single vector in the ORIGINAL 768-dim activation space to
score held-out points against via a simple dot product -- exactly the
operation the paper's gate needs (AUROC of vecs @ direction). An MLP's
first-order local linearization (the gradient of its class-1 logit,
evaluated at a representative input) DOES give a single 768-dim vector,
so it can be scored with the identical bootstrap-CI/AUROC protocol as the
three existing estimators, apples-to-apples.

Direction = grad_x f_1(x) at x = mean of the direction-fit set's activations
(both classes pooled) -- the standard "vanilla gradient" saliency
construction, i.e. the first-order Taylor term of the network's decision
function at a representative point. This is a genuinely non-linear
estimator (the MLP itself is non-linear; only the LOCAL projection used to
score it is linear, exactly as diff-of-means/LR/LDA are themselves single
global linear directions).

Reuses code/44's exact split, extraction and bootstrap-CI machinery so the
new estimator's numbers sit in the same table.
"""
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
KERNEL_PATH = ROOT / "kaggle_kernels" / "paper1-causal-patch-tier1-validated" / "run_causal_patch_tier1_validated.py"
OUT_PATH = ROOT / "results" / "nonlinear_direction_estimator.json"

MLP_HIDDEN = 16
MLP_EPOCHS = 500
MLP_LR = 0.01
MLP_WEIGHT_DECAY = 1e-2
MLP_SEED = 42


def load_kernel_module():
    spec = importlib.util.spec_from_file_location("tier1_kernel", KERNEL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TinyMLP(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.Tanh(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mlp_gradient_direction(vecs, labels, seed=MLP_SEED):
    """Train a small MLP (2-layer, tanh) to separate the classes on
    STANDARDIZED features, then take the vanilla-gradient saliency of its
    logit at the class-pooled mean input, mapped back to the ORIGINAL
    (unstandardized) activation space so it can be dotted with raw held-out
    vectors exactly like the other three estimators' directions."""
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(vecs)
    X = scaler.transform(vecs)
    y = labels.astype(np.float32)
    if len(np.unique(y)) < 2:
        return None

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    model = TinyMLP(X.shape[1], MLP_HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(MLP_EPOCHS):
        opt.zero_grad()
        logits = model(X_t)
        loss = loss_fn(logits, y_t)
        loss.backward()
        opt.step()

    model.eval()
    x0 = torch.tensor(X.mean(axis=0, keepdims=True), dtype=torch.float32, requires_grad=True)
    logit = model(x0)
    grad = torch.autograd.grad(logit, x0)[0].detach().numpy().ravel()
    # map the gradient in STANDARDIZED space back to a direction usable on
    # RAW activations: d(logit)/d(raw) = d(logit)/d(std) * d(std)/d(raw) = grad / scale
    grad_raw = grad / scaler.scale_
    norm = np.linalg.norm(grad_raw)
    if norm < 1e-8:
        return None
    return (grad_raw / norm).astype(np.float64)


def bootstrap_ci(direction, test_vecs, test_labels, n_boot=2000, seed=42):
    scores = test_vecs @ direction
    try:
        auroc = roc_auc_score(test_labels, scores)
    except ValueError:
        return None
    rng = np.random.default_rng(seed)
    n = len(test_labels)
    boot_aurocs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = test_labels[idx]
        if len(np.unique(yy)) < 2:
            continue
        boot_aurocs.append(roc_auc_score(yy, scores[idx]))
    ci = (float(np.percentile(boot_aurocs, 2.5)), float(np.percentile(boot_aurocs, 97.5))) if boot_aurocs else (None, None)
    return {"auroc": float(auroc), "bootstrap_ci_95": list(ci), "n_test": int(n)}


def main():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    k = load_kernel_module()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    with open(ROOT / "results" / "vendored_mech_int" / "labeled.pkl", "rb") as f:
        lab = pickle.load(f)
    with open(ROOT / "results" / "gpt2_full_534_judge_labels.json") as f:
        judge_data = json.load(f)
    prompts = lab["prompts"]
    judge_labels = np.array(judge_data["judge_labels"])

    valid_mask = judge_labels >= 0
    valid_idx = np.where(valid_mask)[0]
    correct_idx = [i for i in valid_idx if judge_labels[i] == 1]
    hall_idx = [i for i in valid_idx if judge_labels[i] == 0]
    rng = np.random.default_rng(k.RANDOM_STATE)
    rng.shuffle(correct_idx)
    rng.shuffle(hall_idx)

    n_train_correct = min(k.TRAIN_N_PER_CLASS, int(0.7 * len(correct_idx)) if len(correct_idx) < k.TRAIN_N_PER_CLASS * 2 else k.TRAIN_N_PER_CLASS)
    n_train_hall = min(k.TRAIN_N_PER_CLASS, int(0.7 * len(hall_idx)) if len(hall_idx) < k.TRAIN_N_PER_CLASS * 2 else k.TRAIN_N_PER_CLASS)
    n_train_correct = max(n_train_correct, min(5, len(correct_idx)))
    n_train_hall = max(n_train_hall, min(5, len(hall_idx)))
    train_correct_idx = correct_idx[:n_train_correct]
    train_hall_idx = hall_idx[:n_train_hall]

    n_val_correct = max(1, len(train_correct_idx) // 5)
    n_val_hall = max(1, len(train_hall_idx) // 5)
    direction_fit_idx = train_correct_idx[:-n_val_correct] + train_hall_idx[:-n_val_hall]
    validity_holdout_idx = train_correct_idx[-n_val_correct:] + train_hall_idx[-n_val_hall:]
    print(f"Direction-fit set: {len(direction_fit_idx)}, validity-holdout set: {len(validity_holdout_idx)}", flush=True)

    direction_fit_prompts = [prompts[i] for i in direction_fit_idx]
    direction_fit_labels = np.array([int(judge_labels[i]) for i in direction_fit_idx])
    validity_prompts = [prompts[i] for i in validity_holdout_idx]
    validity_labels = np.array([int(judge_labels[i]) for i in validity_holdout_idx])

    print("Loading GPT-2...", flush=True)
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    model.eval()

    out = {}
    for layer_idx in (k.TARGET_LAYER, k.SECOND_LAYER):
        fit_ffn_vecs, fit_attn_vecs, _ = k.cache_train_activations(direction_fit_prompts, direction_fit_labels, model, tok, device, layer_idx)
        val_ffn_vecs, val_attn_vecs, _ = k.cache_train_activations(validity_prompts, validity_labels, model, tok, device, layer_idx)

        layer_out = {}
        for comp_name, fit_vecs, val_vecs in [("ffn", fit_ffn_vecs, val_ffn_vecs), ("attn", fit_attn_vecs, val_attn_vecs)]:
            direction = mlp_gradient_direction(fit_vecs, direction_fit_labels)
            if direction is None:
                layer_out[f"{comp_name}_mlp_gradient"] = None
                continue
            result = bootstrap_ci(direction, val_vecs, validity_labels)
            layer_out[f"{comp_name}_mlp_gradient"] = result
            print(f"  L{layer_idx} {comp_name} mlp_gradient: {result}", flush=True)
        out[str(layer_idx)] = layer_out

    # cross-check against code/44's existing linear-estimator numbers, if present
    existing_path = ROOT / "results" / "alternative_direction_estimators.json"
    combined_note = None
    if existing_path.exists():
        with open(existing_path) as f:
            existing = json.load(f)
        combined_note = ("Existing linear estimators (diff_of_means, logistic_regression, lda) "
                          "are in results/alternative_direction_estimators.json; this file adds "
                          "mlp_gradient on the identical split for direct comparison.")
        print(f"\n{combined_note}")

    with open(OUT_PATH, "w") as f:
        json.dump({"config": {"mlp_hidden": MLP_HIDDEN, "mlp_epochs": MLP_EPOCHS, "mlp_lr": MLP_LR,
                               "mlp_weight_decay": MLP_WEIGHT_DECAY, "mlp_seed": MLP_SEED},
                   "note": combined_note, "results": out}, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
