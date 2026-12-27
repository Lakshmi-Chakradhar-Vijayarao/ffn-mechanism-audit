"""Gate M (paper_D/GATE_trainmeta_24Dec.md): metadata model (task + log length) fitted on the 2,515
Llama-2-7B RAGTruth training responses; increments of each detector over it on the 450 test responses.
Usage: python -I trainmeta.py <response.jsonl> <source_info.jsonl> <in_p.csv> <scores_six.json> > out.json
"""
import csv, json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

R = [json.loads(l) for l in open(sys.argv[1])]
task_of = {str(json.loads(l)["source_id"]): json.loads(l)["task_type"] for l in open(sys.argv[2])}
TASKS = sorted(set(task_of.values()))
def feats(task, words):
    return [float(task == t) for t in TASKS] + [float(np.log1p(words))]
tr = [r for r in R if r["split"] == "train" and r["model"] == "llama-2-7b-chat"]
Xtr = np.array([feats(task_of[str(r["source_id"])], len(r["response"].split())) for r in tr])
ytr = np.array([int(len(r["labels"]) > 0) for r in tr])
meta = LogisticRegression(max_iter=5000).fit(Xtr, ytr)

rows = list(csv.DictReader(open(sys.argv[3])))
# instrument check: test word counts from text vs released log_words
txt = {str(r["source_id"]): r for r in R if r["split"] == "test" and r["model"] == "llama-2-7b-chat"}
# in_p.csv has 'response' = ReDeEP response index; join via task/log_words is not possible, so use the score file order
# join rows to source_id through the fine-tuned detectors' scores (exact float match; must be unique)
F = json.load(open(sys.argv[4]))
key = {(repr(float(a)), repr(float(b))): str(r["source_id"]) for r, a, b in zip(F["responses"], F["lettucedetect"]["scores"], F["hhem"]["scores"])}
assert len(key) == len(rows), "score pairs not unique"
sid = [key[(repr(float(r["lettucedetect"])), repr(float(r["hhem"])))] for r in rows]
words_txt = np.array([len(txt[s_]["response"].split()) for s_ in sid])
lw_rel = np.array([float(r["log_words"]) for r in rows])
match = float(np.mean(np.abs(np.log1p(words_txt) - lw_rel) < 1e-9))
task = np.array([r["task_type"] for r in rows]); y = np.array([int(r["hallucinated"]) for r in rows])
X = np.array([feats(t, w) for t, w in zip(task, words_txt if match < 0.99 else np.expm1(lw_rel))])
m = meta.predict_proba(X)[:, 1]
dets = {"redeep": "redeep_heldout_score", "tpa": "tpa", "lumina": "lumina", "raglens_llama": "raglens_llama",
        "lettucedetect": "lettucedetect", "hhem": "hhem"}
S = {d: np.array([float(r[c]) for r in rows]) for d, c in dets.items()}

def inc(idx_w):
    out = {"meta_auc": roc_auc_score(y, m, sample_weight=idx_w)}
    for d, s in S.items():
        vals = []
        for seed in range(20):
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                Z = np.c_[m, s]
                p = LogisticRegression(max_iter=5000).fit(Z[a], y[a]).predict_proba(Z[b])[:, 1]
                vals.append((p, m[b], b))
        out[d] = vals
    return out

# fit once (models fixed), bootstrap over responses on the stored out-of-fold predictions
base = inc(None)
def stat(w):
    r = {"meta_auc": roc_auc_score(y, m, sample_weight=w)}
    for d in S:
        diffs = []
        for p, mb, b in base[d]:
            wb = None if w is None else w[b]
            if wb is not None and (wb[y[b] == 1].sum() == 0 or wb[y[b] == 0].sum() == 0):
                continue
            diffs.append(roc_auc_score(y[b], p, sample_weight=wb) - roc_auc_score(y[b], mb, sample_weight=wb))
        r[d] = float(np.mean(diffs))
    return r
pt = stat(None)
rng = np.random.default_rng(12345); n = len(y); boots = []
for _ in range(2000):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    boots.append(stat(w))
res = {"word_count_match": match, "n_train": int(len(ytr)), "train_rate": float(ytr.mean())}
for k in pt:
    res[k] = {"point": pt[k], "ci": np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist()}
print(json.dumps(res, indent=1))
