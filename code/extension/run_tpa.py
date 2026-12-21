# Runs TPA's released 3_detect_ragtruth.py (repo commit f35e78a) unmodified on its released
# Llama-2-7B features, and records the per-response test probabilities it computes.
# The only addition: roc_auc_score inside their module is wrapped to log its inputs.
import importlib.util, json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.environ["TPA_REPO"], "code/3_detect_ragtruth.py")  # TPA clone at commit f35e78a
sys.argv = [SRC, "--model_name", "7b"]
spec = importlib.util.spec_from_file_location("tpa_detect", SRC)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
calls = []
_orig = m.roc_auc_score
def logged(y_true, y_score, *a, **k):
    calls.append((list(map(int, y_true)), list(map(float, y_score)))); return _orig(y_true, y_score, *a, **k)
m.roc_auc_score = logged
q = m.load_and_process_data("7b", m.MODEL_MAP["7b"])
ids = q[q["split"] == "test"]["source_id"].astype(str).tolist()
res = m.train_standard_strategy(q, "7b", m.MODEL_MAP["7b"])
assert len(calls) == 5 and all(len(c[1]) == len(ids) for c in calls)
import numpy as np
mean_score = np.mean([c[1] for c in calls], axis=0).tolist()
out = {"source": "TPA 3_detect_ragtruth.py, commit f35e78a5bbc8e75035810b3812a23a6ad73b8bb2, unmodified",
       "test_source_ids": ids, "labels": calls[0][0],
       "per_seed_scores": [c[1] for c in calls], "score_mean_over_seeds": mean_score,
       "per_seed_metrics": res.to_dict(orient="records"),
       "auc_mean": float(res["auc"].mean()), "auc_std": float(res["auc"].std())}
OUTD = os.path.join(os.environ.get("EXT_RESULTS", os.path.join(HERE, "..", "..", "results", "extension")), "tpa")
os.makedirs(OUTD, exist_ok=True)
json.dump(out, open(os.path.join(OUTD, "tpa_scores_7b.json"), "w"))
print("AUC mean %.4f sd %.4f" % (out["auc_mean"], out["auc_std"]))
