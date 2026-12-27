import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
D = pd.read_csv(sys.argv[1]); y = D.hallucinated.values; T = D.task_type.values
DET = {'LUMINA':'lumina','ReDeEP':'redeep_heldout_score','RAGLens':'raglens_llama','TPA':'tpa','HHEM':'hhem','LettuceDetect':'lettucedetect'}
PAPER = {'LUMINA':0.042,'ReDeEP':0.018,'RAGLens':0.092,'TPA':0.048,'HHEM':0.093,'LettuceDetect':0.121}
dm = pd.get_dummies(T).values.astype(float); lw = D.log_words.values[:,None]; nc = D.n_chunks.values[:,None].astype(float)
tc = pd.factorize(T)[0][:,None].astype(float)
def meta(kind):
    if kind=='paper': return np.hstack([dm, lw, nc])
    if kind=='M1': return np.hstack([dm, lw, nc, dm*lw, dm*nc])
    if kind=='M2': return np.hstack([tc, lw, nc])
strata = np.array([f'{a}_{b}' for a,b in zip(T,y)])
def oof(X, kind, seeds=range(20)):
    out = np.zeros((len(seeds), len(y)))
    for k, sd in enumerate(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, strata):
            if kind=='M2':
                m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0, categorical_features=[0]).fit(X[tr], y[tr])
                out[k,te] = m.predict_proba(X[te])[:,1]
            else:
                sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=1e6, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
                out[k,te] = m.decision_function(sc.transform(X[te]))
    return out.mean(0)
rng = np.random.default_rng(0); idx = [np.where(T==t)[0] for t in np.unique(T)]
def boot(a, b):
    d = []
    for _ in range(2000):
        ii = np.concatenate([rng.choice(v, len(v)) for v in idx]); d.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return [float(np.percentile(d,2.5)), float(np.percentile(d,97.5))]
res = {}
for kind in ['paper','M1','M2']:
    M = meta(kind); base = oof(M, kind); res[kind] = {'meta_auc': roc_auc_score(y, base)}
    for name, col in DET.items():
        X = np.hstack([M, D[col].values[:,None]]); full = oof(X, kind)
        res[kind][name] = {'inc': roc_auc_score(y, full) - roc_auc_score(y, base), 'ci': boot(full, base)}
res['I0'] = {n: {'ours': res['paper'][n]['inc'], 'paper': PAPER[n], 'ok': abs(res['paper'][n]['inc']-PAPER[n]) <= 0.015} for n in DET}
res['I0_pass'] = all(v['ok'] for v in res['I0'].values())
if res['I0_pass']:
    for kind in ['M1','M2']:
        for n in DET:
            a, b = res['paper'][n], res[kind][n]
            same = (a['ci'][0] > 0) == (b['ci'][0] > 0)
            b['verdict'] = 'ROBUST' if (abs(b['inc']-a['inc']) <= 0.02 and same) else 'FRAGILE'
print(json.dumps(res, indent=1, default=float))
