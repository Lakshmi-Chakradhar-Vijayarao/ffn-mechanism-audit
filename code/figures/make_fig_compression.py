"""Figure 1: pooled vs within-task pair AUROC for the six detectors (Llama-2-7B, 450 RAGTruth test responses).

Reads only the frozen readout files:
  extension/runs/readout_all/p_x.json            (ReDeEP held out, LUMINA, TPA, RAGLens)
  nulls/supp_v4_additions/results/gate_r3/r3_P2_L.json  (HHEM-2.1, LettuceDetect)
  nulls/supp_v4_additions/results/redeep_reanalysis_7B.json  (metadata model, within-task pairs; same shared folds)
Usage: python3 -I make_fig_compression.py <paper_D dir> <nulls dir>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D, N = sys.argv[1], sys.argv[2]
a = json.load(open(f"{D}/extension/runs/readout_all/p_x.json"))
b = json.load(open(f"{N}/supp_v4_additions/results/gate_r3/r3_P2_L.json"))
src = {**a, **{k: v for k, v in b.items() if k.startswith(("hhem", "lettucedetect"))}}
DET = [("redeep", "ReDeEP (held out)"), ("lumina", "LUMINA"), ("tpa", "TPA"),
       ("hhem", "HHEM-2.1"), ("raglens_llama", "RAGLens"), ("lettucedetect", "LettuceDetect")]
rows = sorted(DET, key=lambda d: src[f"{d[0]}_within"]["point"])
meta_pooled = a["meta_pooled"]["point"]

INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
C_POOL, C_WITH = "#E69F00", "#0072B2"  # Okabe-Ito orange / blue (CVD-safe pair)

fig, ax = plt.subplots(figsize=(6.4, 3.5))
for y, (k, name) in enumerate(rows):
    p, w = src[f"{k}_pooled"], src[f"{k}_within"]
    ax.plot([w["point"], p["point"]], [y - 0.14, y + 0.14], color=GRID, lw=1.5, zorder=1)
    for s, c, dy in ((p, C_POOL, 0.14), (w, C_WITH, -0.14)):
        ax.plot(s["ci"], [y + dy, y + dy], color=c, lw=1.2, alpha=0.6, zorder=2)
        ax.plot(s["point"], y + dy, "o", ms=6.5, color=c, mec="white", mew=1.2, zorder=3)
meta_within = json.load(open(f"{N}/supp_v4_additions/results/redeep_reanalysis_7B.json"))["meta_within"]["point"]
ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
ax.axvline(meta_pooled, color=C_POOL, lw=0.9, ls="--")
ax.axvline(meta_within, color=C_WITH, lw=0.9, ls="--")
top = len(rows) - 0.3
ax.text(0.5 - 0.004, top, "chance", color=MUTED, fontsize=6.5, ha="right", va="bottom")
ax.text(meta_within + 0.004, top, f"metadata,\nwithin-task ({meta_within:.3f})", color=INK, fontsize=6.5, ha="left", va="bottom")
ax.text(meta_pooled + 0.004, top, f"metadata,\npooled ({meta_pooled:.3f})", color=INK, fontsize=6.5, ha="left", va="bottom")
ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=8, color=INK)
ax.set_xlim(0.40, 0.90)
ax.set_ylim(-0.5, len(rows) + 0.35)
ax.set_xlabel("Pair AUROC (95% bootstrap interval)", fontsize=8, color=INK)
ax.tick_params(axis="x", labelsize=7, colors=MUTED)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
pool = [src[f"{k}_pooled"]["point"] for k, _ in rows]
wit = [src[f"{k}_within"]["point"] for k, _ in rows]
ax.plot([], [], "o", color=C_POOL, label=f"pooled (spread {max(pool) - min(pool):.3f})")
ax.plot([], [], "o", color=C_WITH, label=f"within-task pairs (spread {max(wit) - min(wit):.3f})")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f"{D}/figures/compression.pdf")
fig.savefig(f"{D}/figures/compression.png", dpi=200)
print({"pooled": [round(x, 4) for x in pool], "within": [round(x, 4) for x in wit],
       "spread_pooled": round(max(pool) - min(pool), 4), "spread_within": round(max(wit) - min(wit), 4)})
