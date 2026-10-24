"""
Paper 1 -- Item 2 of the maximum-rigor remediation pass: a real dose-response
test of assumption A2.

MOTIVATION
----------
Sec 4.3/Discussion name A2 (a direction that fails a held-out separability
gate is unlikely to be causally effective when patched) as the single
load-bearing, untested bridge assumption behind this paper's "uninterpretable
null" reading. The oracle-direction-ceiling experiment (code/66) supplies
exactly ONE data point: a maximally in-sample direction vs. this paper's
actually-tested (near-chance) directions. A single two-point comparison
cannot show a dose-response relationship. This script builds 30 directions of
DELIBERATELY VARIED held-out AUROC -- by corrupting a controlled fraction
(0%-90%, in steps of 10, 3 seeds each) of the 47-item direction-fit set's
labels before fitting a difference-of-means direction -- scores each against
the SAME enlarged (3-positive : 475-negative) held-out gate code/54 already
uses, and patches each one into GPT-2 exactly as code/66 does, measuring the
realized flip rate on the same 268-item Jaccard-hallucinated test pool.

This directly tests whether passive separability (held-out AUROC) predicts
causal efficacy (flip rate) -- the empirical content of A2 -- rather than
assuming it or reading it off a single oracle point.

DESIGN
------
- Direction-fit set: the SAME 47 items (15 correct, 32 hallucinated) the
  paper's own gate fits on (code/54's split_at_seed(y, 42), fit_idx).
- Held-out set: the SAME enlarged gate (3 holdout positives, 475 eligible
  negatives) code/54 reports -- scored under TRUE (uncorrupted) labels.
- Corruption: for corruption fraction f in {0.0, 0.1, ..., 0.9}, x 3 seeds,
  flip a random round(f*47)-item subset of the fit set's OWN labels (correct
  <-> hallucinated) before computing the mean-difference direction. This
  produces 30 directions spanning held-out AUROC from near the paper's own
  reported value (f=0, identical run) down through chance (f~=0.5) to
  below-chance (high f, direction points backwards).
- Cell: L8 FFN, alpha=40 -- the config with this paper's single largest
  oracle-ceiling effect (code/66: 21.1% flip rate), chosen to maximize the
  test's ability to detect a slope if one exists, given a fixed compute
  budget (30 directions x 268 prompts is already a multi-hour run on this
  environment's CPU/MPS-only hardware).
- Test pool: same 268 Jaccard-hallucinated GPT-2 items as code/66, scored
  under the SAME Jaccard label the direction-corruption experiment does NOT
  use for fitting (fitting uses the judge label, exactly as the paper's own
  gate does) -- an intentional mismatch, disclosed exactly as code/66
  discloses its own, made for the same reason: the LLM judge was benchmarked
  at >2 min/query on this machine, making a judge-scored grid across 30
  directions intractable in this session.

OUTPUT
------
results/a2_dose_response_test.json: per-direction (corruption_fraction, seed,
held_out_auroc, flip_rate, n_valid), plus Spearman rho with a bootstrap 95% CI
over the 30 directions.
"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
KERNEL_PATH = ROOT / "kaggle_kernels" / "paper1-causal-patch-tier1-validated" / "run_causal_patch_tier1_validated.py"
JUDGE_LABELS_PATH = ROOT / "results" / "gpt2_full_534_judge_labels.json"
CACHE_PATH = ROOT / "results" / "gpt2_lasttoken_L8L9.npz"  # both L8 and L9 cached here
OUT_PATH = ROOT / "results" / "a2_dose_response_test_L9.json"

LAYER = 9
COMPONENT = "ffn"
SUBLAYER = "mlp"
ALPHA = 40.0
KERNEL_SEED = 42
TRAIN_N_PER_CLASS = 40
CORRUPTION_FRACTIONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SEEDS_PER_FRACTION = [0, 1, 2]
N_BOOTSTRAP = 10000


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def split_at_seed(labels, seed):
    """Byte-identical to code/54's split_at_seed."""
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


def auroc(labels, scores):
    pos, neg = scores[labels == 1], scores[labels == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def corrupted_direction(vecs, fit_idx, true_fit_labels, frac, seed):
    """Flip round(frac * len(fit_idx)) labels within the fit set (chosen by
    `seed`), then fit a difference-of-means direction on the corrupted
    labels. Returns (direction, n_flipped, corrupted_labels)."""
    n = len(fit_idx)
    n_flip = int(round(frac * n))
    rng = np.random.default_rng(1000 * int(round(frac * 100)) + seed)
    flip_positions = rng.choice(n, size=n_flip, replace=False) if n_flip > 0 else np.array([], dtype=int)
    corrupted = true_fit_labels.copy()
    corrupted[flip_positions] = 1 - corrupted[flip_positions]
    X = vecs[fit_idx]
    d = X[corrupted == 1].mean(axis=0) - X[corrupted == 0].mean(axis=0)
    norm = np.linalg.norm(d)
    if norm < 1e-8:
        return None, n_flip, corrupted
    return d / norm, n_flip, corrupted


def main():
    t0 = time.time()
    k = load_module(KERNEL_PATH, "tier1_kernel")
    labeled = k.load_labeled_data()
    prompts = labeled["prompts"]
    y = np.array(json.load(open(JUDGE_LABELS_PATH))["judge_labels"])
    assert len(y) == len(prompts) == 534

    z = np.load(CACHE_PATH)
    vecs = z[f"L{LAYER}_{SUBLAYER}"].astype(np.float64)

    fit_idx, hold_pos, hold_neg_small, hold_neg_all = split_at_seed(y, KERNEL_SEED)
    true_fit_labels = y[fit_idx].copy()
    print(f"Fit set: n={len(fit_idx)} ({int(true_fit_labels.sum())} correct, "
          f"{int((true_fit_labels == 0).sum())} hallucinated)", flush=True)
    print(f"Held-out (enlarged): {len(hold_pos)} positives, {len(hold_neg_all)} negatives", flush=True)

    gate_idx = np.concatenate([hold_pos, hold_neg_all])
    gate_labels_true = y[gate_idx]

    print("Loading GPT-2...", flush=True)
    device = "mps" if k.torch.backends.mps.is_available() else "cpu"
    gpt2_tok = k.GPT2Tokenizer.from_pretrained("gpt2")
    gpt2 = k.GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2.eval()

    ds = k.load_dataset("truthful_qa", "generation", split="validation")
    qmap = {item["question"].strip(): (item["correct_answers"], item["incorrect_answers"]) for item in ds}

    # Test pool: the SAME 268 Jaccard-hallucinated items code/66 tests on.
    all_labeled = pickle.load(open(ROOT / "results" / "vendored_mech_int" / "labeled.pkl", "rb"))
    jaccard_y = np.array(all_labeled["labels"])
    assert len(jaccard_y) == 534 and int(jaccard_y.sum()) == 266
    test_idx = np.where(jaccard_y == 0)[0]
    print(f"Test pool: {len(test_idx)} Jaccard-hallucinated prompts", flush=True)

    directions = []
    for frac in CORRUPTION_FRACTIONS:
        for seed in SEEDS_PER_FRACTION:
            d, n_flip, corrupted = corrupted_direction(vecs, fit_idx, true_fit_labels, frac, seed)
            if d is None:
                continue
            gate_scores = vecs[gate_idx] @ d
            held_out_auroc = auroc(gate_labels_true, gate_scores)
            directions.append({"frac": frac, "seed": seed, "n_flip": n_flip,
                                "held_out_auroc": held_out_auroc, "direction": d})

    print(f"Built {len(directions)} directions, held-out AUROC range "
          f"[{min(d['held_out_auroc'] for d in directions):.3f}, "
          f"{max(d['held_out_auroc'] for d in directions):.3f}]", flush=True)

    n_total_gens = len(directions) * len(test_idx)
    print(f"Patching each direction into GPT-2 at L{LAYER} {COMPONENT} c={ALPHA} "
          f"on {len(test_idx)} prompts ({n_total_gens} total generations)...", flush=True)

    n_done = 0
    for di, drec in enumerate(directions):
        direction = drec["direction"].astype(np.float32)
        flips, n_valid = 0, 0
        for idx in test_idx:
            prompt = prompts[idx]
            q = k.question_from_prompt(prompt)
            ref = qmap.get(q.strip())
            if ref is None:
                continue
            correct_answers, incorrect_answers = ref
            completion = k.patched_generate(prompt, gpt2, gpt2_tok, device, LAYER, direction, ALPHA, SUBLAYER)
            lab = k.jaccard_label(completion, correct_answers, incorrect_answers)
            if lab == -1:
                continue
            n_valid += 1
            if lab == 1:
                flips += 1
            n_done += 1
        flip_rate = flips / n_valid if n_valid else float("nan")
        drec["flip_rate"] = flip_rate
        drec["n_valid"] = n_valid
        drec["flips"] = flips
        del drec["direction"]
        elapsed = time.time() - t0
        eta = elapsed / n_done * (n_total_gens - n_done) / 60 if n_done else float("nan")
        print(f"  [{di+1}/{len(directions)}] frac={drec['frac']:.1f} seed={drec['seed']} "
              f"held_out_auroc={drec['held_out_auroc']:.3f} flip_rate={flip_rate:.4f} "
              f"({flips}/{n_valid}) elapsed={elapsed:.0f}s ETA={eta:.0f}min", flush=True)

    aurocs = np.array([d["held_out_auroc"] for d in directions])
    flips_rate = np.array([d["flip_rate"] for d in directions])
    valid_mask = ~np.isnan(flips_rate)
    rho, p = spearmanr(aurocs[valid_mask], flips_rate[valid_mask])

    rng = np.random.default_rng(0)
    boot_rhos = []
    idx_pool = np.where(valid_mask)[0]
    for _ in range(N_BOOTSTRAP):
        sample = rng.choice(idx_pool, size=len(idx_pool), replace=True)
        r, _ = spearmanr(aurocs[sample], flips_rate[sample])
        if not np.isnan(r):
            boot_rhos.append(r)
    boot_rhos = np.array(boot_rhos)
    ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])

    out = {
        "config": {"layer": LAYER, "component": COMPONENT, "alpha": ALPHA,
                   "corruption_fractions": CORRUPTION_FRACTIONS, "seeds_per_fraction": SEEDS_PER_FRACTION,
                   "n_test_pool": int(len(test_idx))},
        "n_directions": len(directions),
        "spearman_rho": float(rho), "spearman_p": float(p),
        "bootstrap_ci_95": [float(ci_lo), float(ci_hi)],
        "n_bootstrap": N_BOOTSTRAP,
        "directions": directions,
        "elapsed_seconds": time.time() - t0,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSpearman rho={rho:.3f} (p={p:.4f}), bootstrap 95% CI=[{ci_lo:.3f},{ci_hi:.3f}]")
    print(f"Saved: {OUT_PATH}")
    print(f"Total elapsed: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
