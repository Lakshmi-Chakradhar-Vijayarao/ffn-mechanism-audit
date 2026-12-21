# ---- LUMINA on RAGTruth Llama-2-7B test responses (450), Gate X. ----
# LUMINA's released lumina.py (commit c43ff41) is cloned and used unmodified.
# Paper settings: lambda = 0.5, cosine kernel, top-100 MMD; response score = mean of token scores (Eq. 2);
# d' = the retrieved documents of another data point (App. D). Here: another test source of the same task,
# drawn once with a fixed seed. Model: Llama-2-7b-chat, fp16 weights on 2xT4.
# Precision (v2): lumina.py assumes fp32 outputs (README loads the model without a dtype, i.e. fp32). With fp16 weights its
# entropy clamp (1e-8 -> 0 in fp16) gives NaN and its MMD mixes fp32 probs with fp16 embeddings. We therefore wrap
# lm_head and the embedding lookup LUMINA uses so they return fp32; lumina.py itself is unmodified.
import time, numpy as np
LUMINA_COMMIT = "c43ff41d872b05f659dcb3ad3a6dd78226954319"
DRY = os.environ.get("KDRY") == "1"
OUT = os.environ.get("KOUT", "/kaggle/working")
def main():
    if not DRY:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.56.1", "huggingface_hub==0.34.4", "accelerate"], check=True)
        check_gpus(2)
    import torch
    from transformers import AutoModelForCausalLM
    lp = os.environ.get("KLUMINA", "/kaggle/tmp/LUMINA")
    if not os.path.exists(lp):
        subprocess.run(["git", "clone", "-q", "https://github.com/deeplearning-wisc/LUMINA.git", lp], check=True)
    subprocess.run(["git", "-C", lp, "checkout", "-q", LUMINA_COMMIT], check=True)
    sys.path.insert(0, lp); from lumina import LUMINA
    resp, src = get_ragtruth(os.environ.get("KRAGTRUTH", "/kaggle/tmp/RAGTruth"))
    S = {s["source_id"]: s for s in src}
    test = sorted([r for r in resp if r["model"] == "llama-2-7b-chat" and r["split"] == "test"], key=lambda r: int(r["source_id"]))
    assert len(test) == 450, len(test)
    def ctx(s):
        si = s["source_info"]
        if s["task_type"] == "QA": return si["passages"]
        if s["task_type"] == "Summary": return si
        return str(si)
    by_task = {}
    for r in test: by_task.setdefault(S[r["source_id"]]["task_type"], []).append(r["source_id"])
    rng = np.random.default_rng(20261220)
    items = []
    for r in test:
        s = S[r["source_id"]]; pool = [x for x in by_task[s["task_type"]] if x != r["source_id"]]
        rid = pool[int(rng.integers(len(pool)))]
        c, c2 = ctx(s), ctx(S[rid])
        n = s["prompt"].count(c)
        assert n >= 1, ("context not found", r["source_id"])
        items.append(dict(id=r["id"], source_id=r["source_id"], task=s["task_type"], random_source_id=rid, n_ctx_matches=n,
                          prompt=s["prompt"], prompt_rand=s["prompt"].replace(c, c2, 1), response=r["response"],
                          label=int(len(r["labels"]) > 0)))
    json.dump([{k: v for k, v in it.items() if k not in ("prompt", "prompt_rand", "response")} for it in items],
              open(os.path.join(OUT, "lumina_items.json"), "w"))
    class F32(torch.nn.Module):
        def __init__(self, inner): super().__init__(); self.inner = inner
        def forward(self, *a, **k): return self.inner(*a, **k).float()
    def wrap(m):
        m.lm_head = F32(m.lm_head); emb32 = F32(m.model.embed_tokens); m.get_input_embeddings = lambda: emb32
        return m
    if DRY:
        path = os.environ["KTINY"]; tok = load_tokenizer(os.environ["KTOK"]); items = items[:3]
        model = wrap(AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16).eval())
        det = LUMINA(model, tok, kernel="cosine", lam=0.5, device="cpu")
    else:
        path = get_llama()
        tok = load_tokenizer(path)
    dm = {"model.embed_tokens": 1, "model.rotary_emb": 1, "model.norm": 1, "lm_head": 1}
    for i in range(32): dm["model.layers.%d" % i] = 0 if i < 28 else 1
    if not DRY:
        model = wrap(AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16, device_map=dm,
                                                          attn_implementation="sdpa").eval())
        det = LUMINA(model, tok, kernel="cosine", lam=0.5, device="cuda:1")
    outp = os.path.join(OUT, "lumina_scores_7b.jsonl")
    done = set()
    if os.path.exists(outp): done = {json.loads(l)["id"] for l in open(outp)}
    t0 = time.time(); k = 0
    with open(outp, "a") as f:
        for it in items:
            if it["id"] in done: continue
            t = time.time()
            h, mmd, ipr = det.predict(it["prompt"], it["prompt_rand"], it["response"])
            if not (torch.isfinite(h).all() and torch.isfinite(mmd).all() and torch.isfinite(ipr).all()):
                print("NON-FINITE SCORE at", it["id"], "; stopping", flush=True); sys.exit(9)
            rec = {x: it[x] for x in ["id", "source_id", "task", "random_source_id", "n_ctx_matches", "label"]}
            rec.update(score=float(h.float().mean()), mmd=float(mmd.float().mean()), ipr=float(ipr.float().mean()),
                       n_tokens=int(h.shape[0]), sec=round(time.time() - t, 3))
            f.write(json.dumps(rec) + "\n"); f.flush(); k += 1
            if k in (1, 5, 10, 25) or k % 50 == 0:
                el = time.time() - t0
                print("done %d/%d  %.2fs/resp  projected total %.1f min  maxmem %s" % (
                    k, len(items), el / k, el / k * len(items) / 60,
                    [] if DRY else [round(torch.cuda.max_memory_allocated(g) / 2**30, 1) for g in range(2)]), flush=True)
            del h, mmd, ipr
            if not DRY: torch.cuda.empty_cache()
    R = [json.loads(l) for l in open(outp)]
    from sklearn.metrics import roc_auc_score
    if len(set(r["label"] for r in R)) < 2: print("dry run done", len(R)); return
    auc = roc_auc_score([r["label"] for r in R], [r["score"] for r in R])
    json.dump({"n": len(R), "auroc_450": auc, "published": 0.7646, "within_0.02": bool(abs(auc - 0.7646) <= 0.02),
               "lumina_commit": LUMINA_COMMIT, "llama": [LLAMA_REPO, LLAMA_REV], "dtype": "float16 weights; lm_head + embedding lookup outputs cast to float32",
               "transformers": __import__("transformers").__version__, "torch": torch.__version__},
              open(os.path.join(OUT, "lumina_summary.json"), "w"), indent=1)
    print("LUMINA AUROC on 450: %.4f (published 0.7646)" % auc, flush=True)
main()
