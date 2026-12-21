# ---- RAGLens fits on the encoded features (CPU). RAGLens class used unmodified (commit e10ed58): fit() loads the
# features from save_path; test scoring = clf.predict_proba(features[:, top_k_indices])[:, 1], i.e. RAGLens.predict_proba
# after its own encoding step. MODE=main: settings S_all, S_task, S_llama. MODE=R: random 1000-feature sets (llama train).
import glob, time, numpy as np
MODE = os.environ.get("KMODE", "__MODE__"); R0, R1 = int(os.environ.get("KR0", "__R0__")), int(os.environ.get("KR1", "__R1__"))
OUT = os.environ.get("KOUT", "/kaggle/working"); IN = os.environ.get("KIN", "/kaggle/input")
RAGLENS_COMMIT = "e10ed5824ae35bac4957dfe13615d9e40c0555cf"; RL = os.environ.get("KRAGLENS", "/kaggle/tmp/RAGLens")
def load_feats(tags):
    X, M = [], []
    for tag in tags:
        for j in sorted(glob.glob(os.path.join(IN, "**", "feats", "%s_g*_*.json" % tag), recursive=True)):
            M += json.load(open(j)); X.append(np.load(j[:-5] + ".npy"))
    X = np.concatenate(X); order = np.argsort([m["uid"] for m in M], kind="stable")
    X, M = X[order], [M[i] for i in order]
    assert len({m["uid"] for m in M}) == len(M)
    return X, M
def main():
    if not os.environ.get("KDRY"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "interpret==0.7.2"], check=True)
        if not os.path.exists(RL):
            subprocess.run(["git", "clone", "-q", "https://github.com/gzxiong/RAGLens.git", RL], check=True)
        subprocess.run(["git", "-C", RL, "checkout", "-q", RAGLENS_COMMIT], check=True)
    sys.path.insert(0, os.path.join(RL, "src"))
    from RAGLens import RAGLens
    from sklearn.metrics import roc_auc_score
    X, M = load_feats(["A"] if MODE in ("R", "llama") else ["A", "B"])
    print("features", X.shape, X.dtype, flush=True)
    split = np.array([m["uid"].split("-")[1] for m in M]); task = np.array([m["uid"].split("-")[0] for m in M])
    gen = np.array([m["model"] for m in M]); y = np.array([m["label"] for m in M])
    te = np.where(split == "test")[0]; te450 = np.where((split == "test") & (gen == "llama-2-7b-chat"))[0]
    assert len(te450) == 450 and (MODE == "R" or len(te) == 2700)
    def fit_score(tr, cols=None, tag=""):
        t = time.time()
        Xtr = X[tr] if cols is None else X[tr][:, cols]
        td = OUT if os.environ.get("KDRY") else "/kaggle/tmp"; os.makedirs(td, exist_ok=True)
        sp = os.path.join(td, "tr_%s.npy" % tag); np.save(sp, Xtr)
        rl = RAGLens(tokenizer=None, model=None, sae=None, hookpoint="layers.15", top_k=min(1000, Xtr.shape[1]))
        rl.fit([""] * len(tr), [""] * len(tr), [int(v) for v in y[tr]], save_path=sp)
        Xte = X[te] if cols is None else X[te][:, cols]
        s = rl.clf.predict_proba(Xte[:, rl.top_k_indices])[:, 1]
        os.remove(sp)
        sel = rl.top_k_indices if cols is None else np.asarray(cols)[rl.top_k_indices]
        print("fit", tag, "n_train", len(tr), "%.1f min" % ((time.time() - t) / 60), flush=True)
        return s, [int(v) for v in sel]
    res = {"test_uids": [M[i]["uid"] for i in te], "test_model": gen[te].tolist(), "test_label": y[te].tolist(),
           "test_task": task[te].tolist(), "raglens_commit": RAGLENS_COMMIT}
    if MODE in ("main", "llama"):
        sets = {"S_llama": np.where((split == "train") & (gen == "llama-2-7b-chat"))[0],
                "S_all": np.where(split == "train")[0]}
        if MODE == "llama": sets = {"S_llama": sets["S_llama"]}
        for tname in ([] if MODE == "llama" else ["Summary", "QA", "Data2txt"]):
            sets["S_task_" + tname] = np.where((split == "train") & (task == tname))[0]
        for name, tr in sets.items():
            s, sel = fit_score(tr, tag=name)
            res[name] = {"scores": s.tolist(), "selected": sel, "n_train": int(len(tr)),
                         "auroc_all_test": float(roc_auc_score(y[te], s)),
                         "auroc_450": float(roc_auc_score(y[te][np.isin(te, te450)], s[np.isin(te, te450)]))}
            if name.startswith("S_task_"):
                m = task[te] == name[7:]; res[name]["auroc_own_task_all_gens"] = float(roc_auc_score(y[te][m], s[m]))
            print(name, {k: v for k, v in res[name].items() if k.startswith("auroc")}, flush=True)
            json.dump(res, open(os.path.join(OUT, "raglens_fit_%s.json" % MODE), "w"))
    else:
        tr = np.where((split == "train") & (gen == "llama-2-7b-chat"))[0]
        res["random_sets"] = {}
        for r in range(R0, R1):
            cols = np.sort(np.random.default_rng(1000 + r).choice(X.shape[1], min(1000, X.shape[1]), replace=False))
            s, _ = fit_score(tr, cols=cols, tag="R%d" % r)
            res["random_sets"][r] = {"cols": cols.tolist(), "scores_450": s[np.isin(te, te450)].tolist()}
            json.dump(res, open(os.path.join(OUT, "raglens_R_%d_%d.json" % (R0, R1)), "w"))
    print("FIT DONE", MODE, flush=True)
main()
