"""Gate SB analysis (GATE_second_benchmark_27Dec.md sections 1 and 5).
python analyze.py --ld scores_lettucedetect.json --hhem scores_hhem.json --data-dir <dir with <subset>.parquet> [--out result.json] [--boot 2000] [--seeds 20]

Metadata definition is that of step0_ragbench.py: group one-hot + log1p(words in response) + number of documents, logistic regression,
out-of-fold, 20 seeds x 5 folds stratified by group x label, predictions averaged over seeds. Positive class = hallucinated.
Quantities, per detector d (score = higher means more likely hallucinated):
  pooled AUROC; within AUROC (pair-weighted pool over groups; macro mean over groups as second view);
  Delta_d = pooled - within (pair-weighted) with a 95% percentile interval from a bootstrap over responses stratified by
  group x label (seed 12345, 2,000 resamples, models fixed); M_between = metadata AUROC on between-group pairs;
  between share = fraction of hallucinated-supported pairs in different groups;
  refit increment = AUROC(cross-fitted logistic on metadata + score) - AUROC(cross-fitted logistic on metadata), pooled and within.
Everything is also computed without that detector's truncated rows (metadata refit on the remaining rows).
Counted groups: at least 10 hallucinated and 10 supported. Macro average excludes groups outside the I2 band (rate < 0.03 or > 0.6).
Rows with a missing score (scoring error) are dropped and counted."""
import argparse, json, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

SUBS = "covidqa cuad delucionqa emanual expertqa finqa hagrid hotpotqa msmarco pubmedqa tatqa techqa".split()


def auc_rank(score, y):
    """AUROC with ties as 0.5, via average ranks. Returns nan if a class is missing."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def group_stats(score, y, gi, G):
    """pooled AUC, pair-weighted within AUC, per-group AUC, per-group pair counts (arrays over G groups)."""
    aucs = np.full(G, np.nan); pairs = np.zeros(G)
    for k in range(G):
        m = gi == k
        yk = y[m]; n1 = yk.sum(); n0 = len(yk) - n1
        pairs[k] = n1 * n0
        if n1 and n0:
            aucs[k] = auc_rank(score[m], yk)
    pooled = auc_rank(score, y)
    ok = pairs > 0
    within = np.nansum(aucs[ok] * pairs[ok]) / pairs[ok].sum()
    return pooled, within, aucs, pairs


def between_auc(pooled, within, y, pairs):
    n1 = y.sum(); n0 = len(y) - n1
    tot = n1 * n0
    return (pooled * tot - within * pairs.sum()) / (tot - pairs.sum())


def oof(X, y, strat, seeds):
    pred = np.zeros(len(y))
    for seed in range(seeds):
        o = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
            o[te] = LogisticRegression(max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pred += o / seeds
    return pred


def load(data_dir):
    fr = []
    for s in SUBS:
        d = pd.read_parquet(f"{data_dir}/{s}.parquet", columns=["id", "response", "documents", "adherence_score"])
        d["group"] = s; d["row"] = np.arange(len(d)); fr.append(d)
    df = pd.concat(fr, ignore_index=True)
    df["id"] = df["id"].astype(str)
    df["y"] = (~df["adherence_score"].astype(bool)).astype(int)
    df["logw"] = np.log1p(df["response"].fillna("").str.split().str.len())
    df["ndocs"] = df["documents"].apply(len)
    return df.drop(columns=["response", "documents", "adherence_score"])


def analyse(df, score_col, boot, seeds, rng_seed=12345):
    """df: rows with group, y, logw, ndocs, <score_col>. Returns a dict of results."""
    per = df.groupby("group").agg(n=("y", "size"), n_hall=("y", "sum"), rate=("y", "mean"))
    counted = per[(per.n_hall >= 10) & (per.n - per.n_hall >= 10)]
    groups = list(counted.index)
    macro_groups = [g for g in groups if 0.03 <= counted.loc[g, "rate"] <= 0.6]
    d = df[df.group.isin(groups)].reset_index(drop=True)
    y = d["y"].values; s = d[score_col].values.astype(float)
    gi = d["group"].map({g: i for i, g in enumerate(groups)}).values; G = len(groups)
    strat = (d["group"] + "_" + d["y"].astype(str)).values
    Xm = np.column_stack([pd.get_dummies(d["group"]).values.astype(float), d["logw"].values, d["ndocs"].values])
    meta_pred = oof(Xm, y, strat, seeds)
    # metadata model on pairs
    mp, mw, _, pairs = group_stats(meta_pred, y, gi, G)
    M_between = between_auc(mp, mw, y, pairs)
    n1 = y.sum(); n0 = len(y) - n1
    between_share = 1 - pairs.sum() / (n1 * n0)
    # detector
    pooled, within, aucs, _ = group_stats(s, y, gi, G)
    mac = float(np.nanmean([aucs[groups.index(g)] for g in macro_groups]))
    delta = pooled - within
    det_between = between_auc(pooled, within, y, pairs)
    # stratified bootstrap over responses (group x label), models fixed
    rng = np.random.default_rng(rng_seed)
    cells = [np.where((gi == k) & (y == c))[0] for k in range(G) for c in (0, 1)]
    ds = np.zeros(boot)
    for b in range(boot):
        idx = np.concatenate([rng.choice(c, len(c), replace=True) for c in cells if len(c)])
        p, w, _, _ = group_stats(s[idx], y[idx], gi[idx], G)
        ds[b] = p - w
    lo, hi = np.percentile(ds, [2.5, 97.5])
    # refit increment (cross-fitted logistic, same folds/seeds)
    Xs = np.column_stack([Xm, s])
    ps = oof(Xs, y, strat, seeds)
    sp, sw, _, _ = group_stats(ps, y, gi, G)
    return {"n": int(len(d)), "n_hallucinated": int(n1), "groups_counted": groups, "groups_in_macro": macro_groups,
            "pooled_auroc": float(pooled), "within_auroc_pair_weighted": float(within), "macro_within_auroc": mac,
            "detector_auroc_between_pairs": float(det_between), "delta": float(delta), "delta_ci95": [float(lo), float(hi)],
            "M_between": float(M_between), "between_share": float(between_share),
            "metadata_pooled_auroc": float(mp), "metadata_within_auroc_pair_weighted": float(mw),
            "increment_pooled": float(sp - mp), "increment_within": float(sw - mw),
            "refit_pooled_auroc": float(sp), "refit_within_auroc": float(sw),
            "per_group_auc": {g: float(aucs[i]) for i, g in enumerate(groups)}}


def verdict(res):
    """Frozen rule, section 5. res: {detector: analysis dict (all rows)}."""
    ds = list(res.values())
    conf = all(r["delta_ci95"][0] > 0 for r in ds) and all(r["M_between"] >= 0.70 for r in ds) and all(r["between_share"] >= 0.50 for r in ds)
    notc = all(r["delta_ci95"][1] <= 0.02 for r in ds) or any(r["between_share"] < 0.30 for r in ds)
    note = ""
    if conf and notc:
        # Amendment 1, item 2 (frozen before any detector score): a positive but negligible gap is NOT CONFIRMED
        note = " (Delta reliably positive but bounded at or below 0.02; NOT CONFIRMED per Amendment 1 item 2)"
        return "NOT CONFIRMED" + note
    return ("CONFIRMED" if conf else "NOT CONFIRMED" if notc else "MIXED") + note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ld", required=True); ap.add_argument("--hhem", required=True); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="analysis_result.json"); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    base = load(a.data_dir)
    out = {"gate": "GATE_second_benchmark_27Dec.md", "bootstrap": {"resamples": a.boot, "seed": 12345}, "detectors": {}}
    full = {}
    for name, path in (("lettucedetect", a.ld), ("hhem", a.hhem)):
        j = json.load(open(path))
        sc = pd.DataFrame([{"group": k.split("|", 2)[0], "row": int(k.split("|", 2)[1]), "id": k.split("|", 2)[2], "score": v["score"], "truncated": v["truncated"]} for k, v in j["scores"].items()])
        df = base.merge(sc, on=["group", "row", "id"], how="left", validate="one_to_one")
        assert len(df) == len(base)
        miss = int(df["score"].isna().sum())
        print(f"[{name}] rows {len(base)}, merged scores {len(base) - miss}, missing/error {miss}, truncated {int(df['truncated'].fillna(False).sum())}")
        if miss > 0.01 * len(base):
            sys.exit(f"STOP: more than 1% of rows lack a score for {name}")
        df = df[df["score"].notna()].reset_index(drop=True)
        r_all = analyse(df, "score", a.boot, a.seeds)
        nt = df[~df["truncated"].astype(bool)].reset_index(drop=True)
        r_nt = analyse(nt, "score", a.boot, a.seeds)
        out["detectors"][name] = {"all_rows": r_all, "without_truncated_rows": r_nt, "n_missing": miss, "n_truncated": int(df["truncated"].sum()),
                                  "scored_meta": j["meta"].get("i1")}
        full[name] = r_all
        for tag, r in (("all rows", r_all), ("no truncated", r_nt)):
            print(f"[{name}, {tag}] n={r['n']} pooled {r['pooled_auroc']:.3f} within(pair-wt) {r['within_auroc_pair_weighted']:.3f} macro within {r['macro_within_auroc']:.3f} "
                  f"Delta {r['delta']:+.3f} [{r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f}] M_between {r['M_between']:.3f} between share {r['between_share']:.3f} "
                  f"increment pooled {r['increment_pooled']:+.3f} within {r['increment_within']:+.3f}")
    v = verdict(full)
    out["verdict_all_rows"] = v
    try:
        out["verdict_without_truncated_rows"] = verdict({k: d["without_truncated_rows"] for k, d in out["detectors"].items()})
    except Exception as e:
        out["verdict_without_truncated_rows"] = f"n/a ({e!r})"
    print("\nFrozen-rule verdict (all rows):", v)
    print("Same rule without truncated rows (a robustness view; the gate verdict is the all-rows one):", out["verdict_without_truncated_rows"])
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
