"""Checks added in version 3 (15 Dec 2026), computed from results already in this folder.

1. Holm across the four reseed Wilcoxon tests (Qwen2.5-1.5B-Instruct, 50 reseeds):
   found-vs-random and found-vs-Attention, under the judge and Jaccard labels.
2. A2 gate: held-out AUROC by fit-label corruption fraction, Spearman rho with flip rate
   for signed and folded |AUROC - 0.5|, with a cluster bootstrap over corruption fractions.
3. The original seed-42 direction (larger-model replication kernel) scored on the 50-item
   frozen pool that every reseed shares, and its rank in the reseed distribution.

Usage (from the supplementary root): python code/77_review_checks_reseed_holm_a2_fold.py
Writes results/review_checks_reseed_holm_a2_fold.json.
"""
import json

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

out = {}

r = json.load(open("results/qwen_reseed_direction_results.json"))
S, seeds = r["per_seed"], r["seeds_tested"]
tests, pv = [], []
for lab in ["judge", "jaccard"]:
    g = lambda k: np.array([S[str(s)][f"summary_{lab}_label"][k] for s in seeds])
    f, rd, a = g("ffn_found_flip_rate"), g("ffn_random_flip_rate"), g("attn_found_flip_rate")
    out[f"reseed_{lab}"] = {
        "n_seeds": len(seeds),
        "mean_found_ffn": f.mean(), "mean_random_ffn": rd.mean(), "mean_found_attn": a.mean(),
        "max_found_ffn": f.max(), "seeds_found_ffn_ge_0.12": int((f >= 0.12).sum()),
        "seeds_found_minus_attn_ge_0.12": int(((f - a) >= 0.12).sum()),
    }
    for name, other in [("found_vs_random", rd), ("found_vs_attention", a)]:
        tests.append(f"{lab}:{name}")
        pv.append(wilcoxon(f, other).pvalue)
out["reseed_holm"] = dict(zip(tests, map(float, multipletests(pv, method="holm")[1])))
out["reseed_raw_p"] = dict(zip(tests, map(float, pv)))

rng = np.random.default_rng(0)
for f in ["results/a2_dose_response_test.json", "results/a2_dose_response_test_L9.json"]:
    D = json.load(open(f))["directions"]
    a = np.array([d["held_out_auroc"] for d in D])
    fr = np.array([d["flip_rate"] for d in D])
    fc = np.array([d["frac"] for d in D])
    cell = {"auroc_by_frac": {str(p): float(a[fc == p].mean()) for p in np.unique(fc)}}
    for lab, x in [("signed", a), ("folded", np.abs(a - 0.5))]:
        boots = []
        for _ in range(5000):
            idx = np.concatenate([np.where(fc == p)[0] for p in rng.choice(np.unique(fc), len(np.unique(fc)))])
            if len(set(x[idx])) > 2:
                boots.append(spearmanr(x[idx], fr[idx])[0])
        cell[lab] = {"rho": float(spearmanr(x, fr)[0]), "cluster_boot_ci95": list(map(float, np.percentile(boots, [2.5, 97.5])))}
    rho, p = spearmanr(fc, fr)
    cell["rho_frac_vs_flip"] = {"rho": float(rho), "p": float(p)}
    out[f.split("/")[-1].replace(".json", "")] = cell

ps = json.load(open("kaggle_kernels/paper1-larger-model-replication/output/larger_model_replication_results.json"))["causal_patch"]["per_sample"]
fz = set(r["frozen_test_pool"])
rows = [p for p in ps if p["idx"] in fz]
orig = {"frozen_items_in_300_pool": len(rows)}
for lab in ["judge", "jaccard"]:
    orig[lab] = {arm: sum(p[f"L9_a40_{arm}_{lab}_label"] != p[f"baseline_{lab}_label"] for p in rows)
                 for arm in ["ffn_found", "ffn_rand", "attn_found"]}
fj = np.array([S[str(s)]["summary_judge_label"]["ffn_found_flip_rate"] for s in seeds])
aj = np.array([S[str(s)]["summary_judge_label"]["attn_found_flip_rate"] for s in seeds])
o = orig["judge"]
orig["judge_reseeds_with_found_ffn_ge_original"] = int((fj >= o["ffn_found"] / len(rows)).sum())
orig["judge_reseeds_with_lead_over_attn_ge_original"] = int(((fj - aj) >= (o["ffn_found"] - o["attn_found"]) / len(rows) - 1e-12).sum())
out["original_seed42_on_frozen_pool"] = orig

json.dump(out, open("results/review_checks_reseed_holm_a2_fold.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
