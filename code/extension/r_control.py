"""Gate X §9 R control: within-task pair AUROC (point) on the 450 for RAGLens S_llama vs 200 random 1,000-feature sets.
Usage: python runs/r_control.py <raglens_fit_main.json> <raglens_R_*.json ...>"""
import json, sys, glob
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
__import__("os").environ.setdefault("AUDIT_DIR", __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "redeep_heldout_audit"))
from reanalysis_x import cmat, pair_auc
main = json.load(open(sys.argv[1]))
uids, model, lab, task = main["test_uids"], main["test_model"], main["test_label"], main["test_task"]
keep = [i for i, g in enumerate(model) if g == "llama-2-7b-chat"]
y = np.array([lab[i] for i in keep]); t = np.array([task[i] for i in keep])
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
SAME = [((t[pos] == k).astype(float), (t[neg] == k).astype(float)) for k in sorted(set(t))]
op, on = np.ones(len(pos)), np.ones(len(neg))
def within(s): s = np.asarray(s, float); return pair_auc(cmat(s[pos], s[neg]), op, on, SAME)
sel = within([main["S_llama"]["scores"][i] for i in keep])
R = {}
for f in sys.argv[2:]:
    d = json.load(open(f)); assert d["test_uids"] == uids
    for r, v in d["random_sets"].items(): R[int(r)] = within(v["scores_450"])
vals = np.array([R[r] for r in sorted(R)])
out = {"n_random": len(vals), "selected_within": sel, "random_p50": float(np.percentile(vals, 50)),
       "random_p97_5": float(np.percentile(vals, 97.5)), "random_max": float(vals.max()),
       "percentile_of_selected": float((vals < sel).mean() * 100), "share_random_at_or_above": float((vals >= sel).mean()),
       "beyond_random": bool(sel > np.percentile(vals, 97.5))}
print(json.dumps(out, indent=1))
