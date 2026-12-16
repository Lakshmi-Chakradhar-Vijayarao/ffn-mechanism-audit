"""Step 0 of GATE_redeep_13B_15Dec.md: our re-implemented 7B scores vs ReDeEP's released file.
Usage: python check_7b.py scores_7B.jsonl llama2_7B_response_chunk.json audit_dir > step0.json
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr

ours = {}
for line in open(sys.argv[1]):
    r = json.loads(line); ours[r["id"]] = r
rel = json.load(open(sys.argv[2]))
sys.path.insert(0, sys.argv[3])
import audit as A

out = {"n_ours": len(ours), "n_released": len(rel)}
span_eq = span_n = 0
cells = close = 0
pk_ours, pk_rel = [], []
missing = []
for r in rel:
    o = ours.get(r["id"])
    if o is None:
        missing.append(r["id"]); continue
    if len(o["scores"]) != len(r["scores"]):
        span_n += len(r["scores"]); continue
    for s, t in zip(o["scores"], r["scores"]):
        span_n += 1
        if s["r_span"] != t["r_span"]:
            continue
        span_eq += 1
        if list(s["prompt_attention_score"]) != list(t["prompt_attention_score"]):
            raise SystemExit("head key order differs")
        for k in t["prompt_attention_score"]:
            cells += 1
            close += abs(s["prompt_attention_score"][k] - t["prompt_attention_score"][k]) < 1e-3
        pk_ours.append(list(s["parameter_knowledge_scores"].values()))
        pk_rel.append(list(t["parameter_knowledge_scores"].values()))
pk_ours, pk_rel = np.array(pk_ours), np.array(pk_rel)
rho = [float(spearmanr(pk_ours[:, j], pk_rel[:, j]).correlation) for j in range(pk_rel.shape[1])]
out["missing_ids"] = missing
out["I0a_span_match_frac"] = span_eq / span_n
out["I0b_min_layer_spearman"] = min(rho)
out["I0b_layer_spearman"] = rho
out["I0b_median_rel_diff"] = float(np.median(np.abs(pk_ours - pk_rel) / np.maximum(np.abs(pk_rel), 1e-12)))
out["I0c_head_cell_close_frac"] = close / cells

# I0d: in-sample AUROC with released settings on OUR scores, in released response order
tmp = sys.argv[1] + ".as_released.json"
json.dump([dict(ours[r["id"]], split="test") for r in rel if r["id"] in ours], open(tmp, "w"))
ext, par, lab, resp, meta = A.load(tmp)
o_ext, o_par = A.rank_features(ext, par, lab)
sc = A.chunk_score(ext, par, o_ext, o_par, 3, 4, 0.6, 1)
_, s, y = A.response_level(sc, lab, resp)
out["I0d_insample_auc"] = float(A.auc(y, s))
out["I0d_published"] = A.PUBLISHED
out["I0d_ranking"] = {"heads": [int(x) for x in o_ext[:3]], "layers": [int(x) for x in o_par[:4]]}

out["pass"] = {
    "I0a": out["I0a_span_match_frac"] >= 0.99,
    "I0b": out["I0b_min_layer_spearman"] >= 0.99,
    "I0c": out["I0c_head_cell_close_frac"] >= 0.95,
    "I0d": abs(out["I0d_insample_auc"] - A.PUBLISHED) <= 0.005,
}
out["step0_pass"] = all(out["pass"].values()) and not missing
print(json.dumps(out, indent=1))
