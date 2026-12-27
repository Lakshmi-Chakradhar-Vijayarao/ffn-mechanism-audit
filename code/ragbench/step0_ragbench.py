"""Gate SB Step 0 (GATE_second_benchmark_27Dec.md, sha256 c8e3c4a0..., frozen 2026-12-27 13:18:23 IST).
CPU only, no detector scoring. Positive class = hallucinated (adherence_score False).
python3 -I step0_ragbench.py <dir with <subset>.parquet> <out.json>"""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
D, OUT = sys.argv[1], sys.argv[2]
SUBS = "covidqa cuad delucionqa emanual expertqa finqa hagrid hotpotqa msmarco pubmedqa tatqa techqa".split()
fr = []
for s in SUBS:
    d = pd.read_parquet(f"{D}/{s}.parquet", columns=["id", "response", "documents", "adherence_score", "generation_model_name", "annotating_model_name"])
    d["group"] = s; fr.append(d)
df = pd.concat(fr, ignore_index=True)
df["y"] = (~df["adherence_score"].astype(bool)).astype(int)
df["logw"] = np.log1p(df["response"].fillna("").str.split().str.len())
df["ndocs"] = df["documents"].apply(len)
per = df.groupby("group").agg(n=("y", "size"), n_hall=("y", "sum"), rate=("y", "mean")).reset_index()
per["n_supported"] = per["n"] - per["n_hall"]
per["counted"] = (per["n_hall"] >= 10) & (per["n_supported"] >= 10)
per["I2_flag_rate_outside_0.03_0.6"] = (per["rate"] > 0.6) | (per["rate"] < 0.03)
cnt = df[df["group"].isin(per.loc[per["counted"], "group"])].reset_index(drop=True)
y, g = cnt["y"].values, cnt["group"].values
P, N = np.where(y == 1)[0], np.where(y == 0)[0]
same = g[P][:, None] == g[N][None, :]
between_share = 1 - same.mean()
# metadata model: group one-hot + log1p(words) + n docs, OOF, 20 seeds x 5 folds stratified by group x label
Xg = pd.get_dummies(cnt["group"]).values.astype(float)
X = np.column_stack([Xg, cnt["logw"].values, cnt["ndocs"].values])
strat = pd.Series(g).astype(str) + "_" + pd.Series(y).astype(str)
pred = np.zeros(len(y))
for seed in range(20):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
        m = LogisticRegression(max_iter=5000).fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    pred += oof / 20
def pair_auc(mask):
    sp, sn = pred[P][:, None], pred[N][None, :]
    w = (sp > sn) + 0.5 * (sp == sn)
    return float(w[mask].mean())
M_between = pair_auc(~same); M_within = pair_auc(same); M_pooled = pair_auc(np.ones_like(same))
decided = "NOT CONFIRMED (between share < 0.30)" if between_share < 0.30 else "not decided by Step 0; detector scoring needed"
out = {"gate": "GATE_second_benchmark_27Dec.md", "step": 0, "n_total": int(len(df)), "n_counted": int(len(cnt)),
       "generation_models": df["generation_model_name"].value_counts().to_dict(),
       "annotating_models": df["annotating_model_name"].value_counts().to_dict(),
       "per_subset": per.to_dict("records"), "between_share": float(between_share),
       "metadata_auroc": {"between_pairs": M_between, "within_pairs": M_within, "pooled": M_pooled},
       "step0_rule_outcome": decided}
json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(per.to_string(index=False))
print(f"\nresponses {len(df)}, counted {len(cnt)} (hallucinated {len(P)}), generators {out['generation_models']}, annotators {out['annotating_models']}")
print(f"between share {between_share:.3f} | metadata AUROC between {M_between:.3f}, within {M_within:.3f}, pooled {M_pooled:.3f}")
print("Step 0:", decided)
