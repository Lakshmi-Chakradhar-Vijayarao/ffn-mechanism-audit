"""Figure: between-task and within-task pair AUROC (Llama-2-7B, 450 responses), with the random-candidate range.

Usage: python -I make_fig_pairs.py <redeep_reanalysis_7B.json> <r3_P2_L.json> <out.pdf>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

g = json.load(open(sys.argv[1]))
p = json.load(open(sys.argv[2]))
rows = [  # label, between, within (each {"point", "ci"})
    ("Metadata (no model)", g["meta_between"], g["meta_within"]),
    ("ReDeEP, held out", p["redeep_between"], p["redeep_within"]),
    ("HHEM-2.1 (control)", p["hhem_between"], p["hhem_within"]),
    ("LettuceDetect (control)", p["lettucedetect_between"], p["lettucedetect_within"]),
]
rc = g["random_candidates"]
INK, MUTED, BAND, GRID = "#1f1f1f", "#6b6b6b", "#dcdcdc", "#ececec"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.9), sharey=True)
titles = ["Between-task pairs (73% of pairs)", "Within-task pairs (27% of pairs)"]
for j, ax in enumerate(axes):
    if j == 1:
        lo, hi = rc["within_range"]
        ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
        ax.text((lo + hi) / 2, len(rows) - 0.45, "random heads\nand layers", ha="center", va="bottom",
                fontsize=6.5, color=MUTED, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for i, r in enumerate(rows):
        v = r[1 + j]
        ax.plot(v["ci"], [i, i], color=INK, lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot(v["point"], i, "o", ms=4.5, color=INK, mec="white", mew=0.8, zorder=3)
        ax.text(v["ci"][1] + 0.012, i, f"{v['point']:.2f}", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0.4, 0.95)
    ax.set_ylim(-0.6, len(rows) - 0.2 + (0.5 if j == 1 else 0.5))
    ax.set_title(titles[j], fontsize=8, color=INK, loc="left")
    ax.set_xlabel("AUROC (95% bootstrap interval)", color=MUTED, fontsize=7)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(rows)))
axes[0].set_yticklabels([r[0] for r in rows])
fig.tight_layout(w_pad=1.2)
fig.savefig(sys.argv[3], bbox_inches="tight")
fig.savefig(sys.argv[3].rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
