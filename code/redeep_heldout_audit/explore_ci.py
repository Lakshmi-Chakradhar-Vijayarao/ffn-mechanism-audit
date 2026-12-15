"""ReDeEP within-task AUROC with bootstrap CIs, and the AUROC of each response's task-mean score.

Usage: python -I explore_ci.py <llama2_7B_response_chunk.json> <source_info.jsonl>
Uses audit.py (same folder). Released data only; no model inference.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402


def main():
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    mrow = {m["i"]: m for m in meta}
    o_ext, o_par = A.rank_features(ext, par, lab)
    sc = A.chunk_score(ext, par, o_ext, o_par, A.I, A.J, A.K, A.M)
    rid, s_in, y = A.response_level(sc, lab, resp)
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    hrid, s_ho, y_ho, _ = A.heldout(ext, par, lab, resp, 0)
    assert list(hrid) == list(rid)
    out = {}
    for t in sorted(set(task)):
        m = task == t
        out[t] = {"n": int(m.sum()), "n_halluc": int(y[m].sum()),
                  "insample_auc": A.auc(y[m], s_in[m]),
                  "insample_ci": A.boot_ci(y[m], s_in[m], 0).tolist(),
                  "heldout_auc_seed0": A.auc(y_ho[m], s_ho[m]),
                  "heldout_ci_seed0": A.boot_ci(y_ho[m], s_ho[m], 0).tolist(),
                  "mean_score": float(s_in[m].mean())}
    tm = np.array([out[t]["mean_score"] for t in task])
    out["auc_of_task_mean_score_only"] = A.auc(y, tm)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
