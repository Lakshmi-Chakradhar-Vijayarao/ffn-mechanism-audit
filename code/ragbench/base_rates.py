"""Per-subset hallucination rate vs mean detector score (Gate SB interpretation caveat)."""
import json, sys, pandas as pd
from scipy.stats import spearmanr
dd = sys.argv[1]; R = "results"
S = ["covidqa","cuad","delucionqa","emanual","expertqa","finqa","hagrid","hotpotqa","msmarco","pubmedqa","tatqa","techqa"]
rows = []
for s in S:
    d = pd.read_parquet(f"{dd}/{s}.parquet", columns=["id", "adherence_score"]).reset_index(drop=True)
    d["row"] = d.index; d["subset"] = s; d["y"] = (~d["adherence_score"].astype(bool)).astype(int); rows.append(d)
df = pd.concat(rows)
for det in ("lettucedetect", "hhem"):
    sc = json.load(open(f"{R}/scores_{det}.json"))["scores"]
    df[det] = [sc[f"{a}|{b}|{c}"]["score"] if isinstance(sc[f"{a}|{b}|{c}"], dict) else sc[f"{a}|{b}|{c}"] for a, b, c in zip(df.subset, df.row, df.id)]
g = df.groupby("subset").agg(n=("y", "size"), rate=("y", "mean"), ld_mean=("lettucedetect", "mean"), hhem_mean=("hhem", "mean"))
pd.set_option("display.width", 200); print(g.round(3).to_string())
for c in ("ld_mean", "hhem_mean"):
    r = spearmanr(g["rate"], g[c]); print(f"Spearman(subset rate, {c}) over 12 subsets: {r.correlation:+.3f} (p={r.pvalue:.3f})")
g.round(4).to_csv(f"{R}/subset_base_rates_vs_scores.csv")
