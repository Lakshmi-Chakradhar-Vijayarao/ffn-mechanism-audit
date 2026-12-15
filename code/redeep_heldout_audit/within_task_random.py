"""Descriptive control for gates B/C (not in the frozen gate): random heads and layers within each task.

For each task, 200 random head/layer orders at the published counts (3/4, k=0.6), scaler fit on that
task's chunks, response-level AUROC within the task. No selection, so no optimism.
Usage: python -I within_task_random.py <llama2_7B_response_chunk.json> <source_info.jsonl>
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
    task_of = {m["i"]: src[m["source_id"]] for m in meta}
    ctask = np.array([task_of[r] for r in resp])
    rng = np.random.default_rng(0)
    out = {}
    for t in sorted(set(ctask)):
        rows = ctask == t
        a = []
        for _ in range(200):
            oe, op = list(rng.permutation(A.N_FEAT)), list(rng.permutation(A.N_FEAT))
            sc = A.chunk_score(ext, par, oe, op, A.I, A.J, A.K, A.M, scale_from=rows)
            _, s, y = A.response_level(sc, lab, resp, rows)
            a.append(A.auc(y, s))
        out[t] = {"random_mean": float(np.mean(a)), "random_p2_5_97_5": np.percentile(a, [2.5, 97.5]).tolist()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
