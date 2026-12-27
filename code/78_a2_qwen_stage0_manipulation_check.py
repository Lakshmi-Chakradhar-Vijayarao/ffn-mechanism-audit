"""
Gate A2-Qwen, Stage 0 (manipulation check M), as frozen in
revisions_Dec2026/gpt2_closedbook_split/standalone/GATE_A2_qwen1p5b_27Dec.md
(sha256 84b47a38..., frozen 2026-12-27 13:18:23 IST). Free: numpy over cached
features, no GPU.

Split: code/75's gate_for_seed (TRAIN_N_PER_CLASS=40, 80/20 fit/kernel-holdout).
Fit set = first 32 per class (64 items). Gate = 30 positives (shuffled positions
33-62: 8 kernel-holdout + next 22 remaining) vs 575 negatives (all judge-
hallucinated except the 32 fit items). Layer 9, last-token FFN.
Directions: code/68's corrupted_direction (flip round(f*64) fit labels,
rng seed 1000*round(100f)+s), f in 0.0..0.9, s in {0,1,2}.
M passes iff at split seed 42: (1) mean gate AUROC at f=0 >= 0.59 and
(2) mean(f=0) - mean(f=0.9) >= 0.10; and >= 40 of 50 resplits (seeds 1..50)
satisfy (1).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "kaggle_kernels/paper1-larger-model-replication/output/larger_model_replication_features.npz"
OUT = ROOT / "results/a2_qwen_stage0_manipulation_check.json"
L, TRAIN, FIT, NPOS_GATE = 9, 40, 32, 30
FRACS = [round(0.1 * i, 1) for i in range(10)]
SEEDS = [0, 1, 2]
MDE, DROP, AGREE = 0.59, 0.10, 40

z = np.load(FEAT); X = z["last_ffn"][:, L, :]; y = z["judge_labels"]
pos0 = [int(i) for i in np.where(y == 1)[0]]; neg0 = [int(i) for i in np.where(y == 0)[0]]
assert len(pos0) == 210 and len(neg0) == 607

def split(seed):
    p, n = list(pos0), list(neg0)
    rng = np.random.default_rng(seed); rng.shuffle(p); rng.shuffle(n)
    fit = p[:FIT] + n[:FIT]
    gate_pos = p[FIT:FIT + NPOS_GATE]
    gate_neg = n[FIT:]
    return fit, gate_pos, gate_neg, p, n

def direction(fit, labels):
    v = X[fit]; d = v[labels == 1].mean(0) - v[labels == 0].mean(0)
    nn = np.linalg.norm(d); return d / nn if nn > 1e-8 else None

def corrupted(fit, true, frac, s):
    n = len(fit); k = int(round(frac * n))
    rng = np.random.default_rng(1000 * int(round(frac * 100)) + s)
    lab = true.copy()
    if k: idx = rng.choice(n, size=k, replace=False); lab[idx] = 1 - lab[idx]
    return direction(fit, lab)

def run(seed):
    fit, gp, gn, p, n = split(seed)
    true = y[fit]; gi = gp + gn; gl = y[gi]
    assert gl.sum() == NPOS_GATE and (gl == 0).sum() == 575
    rows = []
    for f in FRACS:
        for s in SEEDS:
            d = corrupted(fit, true, f, s)
            rows.append({"frac": f, "seed": s, "gate_auroc": None if d is None else float(roc_auc_score(gl, X[gi] @ d))})
    m = {f: float(np.mean([r["gate_auroc"] for r in rows if r["frac"] == f])) for f in FRACS}
    # code/75 sanity: kernel-holdout (8 v 8) AUROC of the clean seed-42 direction
    kh = p[FIT:TRAIN] + n[FIT:TRAIN]
    d0 = direction(fit, true)
    kh_auc = float(roc_auc_score(y[kh], X[kh] @ d0))
    return rows, m, kh_auc

rows42, m42, kh42 = run(42)
assert abs(kh42 - 0.65625) < 1e-9, kh42  # matches code/75 seed-42 FFN kernel_holdout_auroc
c1 = m42[0.0] >= MDE; c2 = (m42[0.0] - m42[0.9]) >= DROP
res = {s: run(s)[1] for s in range(1, 51)}
agree1 = sum(res[s][0.0] >= MDE for s in res); agree2 = sum(res[s][0.0] - res[s][0.9] >= DROP for s in res)
M = bool(c1 and c2 and agree1 >= AGREE)
out = {"gate": "GATE_A2_qwen1p5b_27Dec.md", "stage": 0, "sanity_kernel_holdout_auroc_seed42": kh42,
       "seed42": {"mean_auroc_by_frac": m42, "c1_mean_f0_ge_0.59": c1, "c2_drop_ge_0.10": c2,
                  "drop_f0_minus_f09": m42[0.0] - m42[0.9], "directions": rows42},
       "resplits_1_50": {"n_c1": agree1, "n_c2": agree2, "mean_f0": [res[s][0.0] for s in res],
                         "mean_f09": [res[s][0.9] for s in res]},
       "M_passes": M}
OUT.parent.mkdir(exist_ok=True); json.dump(out, open(OUT, "w"), indent=1)
print("sanity kernel-holdout AUROC seed42:", kh42)
print("seed42 mean gate AUROC by f:", {f: round(v, 3) for f, v in m42.items()})
print(f"c1 (f0 >= {MDE}): {c1} | c2 (drop >= {DROP}): {c2} (drop {m42[0.0]-m42[0.9]:.3f})")
f0 = np.array(out['resplits_1_50']['mean_f0'])
print(f"resplits: c1 holds in {agree1}/50 (need {AGREE}); c2 holds in {agree2}/50; f0 mean range [{f0.min():.3f}, {f0.max():.3f}], median {np.median(f0):.3f}")
print("M PASSES:", M)
