"""Fake score files for testing analyze.py. python make_fake_scores.py <data_dir> <out_dir> planted|none
planted: score = group offset (between-group signal) + within-group signal; none: score depends only on the group offset (pooled > within is
then driven by group base rates) ('none' = no within-group signal AND no group signal: pure noise)."""
import sys, json, numpy as np, pandas as pd
D, O, mode = sys.argv[1:4]
SUBS = "covidqa cuad delucionqa emanual expertqa finqa hagrid hotpotqa msmarco pubmedqa tatqa techqa".split()
rng = np.random.default_rng(7)
fr = []
for s in SUBS:
    d = pd.read_parquet(f"{D}/{s}.parquet", columns=["id", "adherence_score"]); d["g"] = s; d["row"] = np.arange(len(d)); fr.append(d)
df = pd.concat(fr, ignore_index=True); df["y"] = (~df.adherence_score.astype(bool)).astype(int)
rate = df.groupby("g").y.mean()
for det, within in (("lettucedetect", 0.8), ("hhem", 0.6)):
    if mode == "planted":
        sc = 2.0 * df.g.map(rate).values + within * df.y.values + rng.normal(0, 1, len(df))
    elif mode == "mixed" and det == "hhem":
        sc = rng.normal(0, 1, len(df))
    elif mode == "mixed":
        sc = 2.0 * df.g.map(rate).values + within * df.y.values + rng.normal(0, 1, len(df))
    else:
        sc = rng.normal(0, 1, len(df))
    sc = 1 / (1 + np.exp(-sc))
    trunc = rng.random(len(df)) < 0.02
    json.dump({"meta": {"fake": True, "mode": mode}, "scores": {f"{g}|{r}|{i}": {"score": float(x), "truncated": bool(t), "n_tokens": 0} for g, r, i, x, t in zip(df.g, df.row, df.id.astype(str), sc, trunc)}}, open(f"{O}/scores_{det}.json", "w"))
