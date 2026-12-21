"""Gate X readouts: assemble the 450-response score file from whichever detectors have finished, run the harness (P2/L)
and baseline-increment 0.13.0 (P1, exact Gate R2 command) per detector. Usage: python runs/readout.py <out_dir>"""
import json, os, subprocess, sys
# Repository layout: this file in code/extension/, detector outputs in results/extension/. Paths below are settings;
# the logic is unchanged from the run reported in the paper.
X = os.path.dirname(os.path.abspath(__file__))
H = os.environ.get("EXT_RESULTS", os.path.join(X, "..", "..", "results", "extension"))
RT = os.environ["RAGTRUTH_DIR"]          # RAGTruth dataset/ (response.jsonl, source_info.jsonl)
REDEEP = os.environ["REDEEP_7B_LOG"]     # ReDeEP release: log/test_llama2_7B/llama2_7B_response_chunk.json
AUDIT = os.environ.get("AUDIT_DIR", os.path.join(X, "..", "redeep_heldout_audit"))
VENV = os.environ.get("VENV_BIN", os.path.dirname(sys.executable))  # must provide python and baseline-increment 0.13.0
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
resp = [json.loads(l) for l in open(os.path.join(RT, "response.jsonl"))]
t450 = sorted([r for r in resp if r["model"] == "llama-2-7b-chat" and r["split"] == "test"], key=lambda r: int(r["source_id"]))
assert len(t450) == 450
by_sid = {r["source_id"]: i for i, r in enumerate(t450)}
F = {"responses": [{"id": r["id"], "source_id": r["source_id"], "model": r["model"]} for r in t450]}
def put(name, sid2score, src):
    assert set(sid2score) == set(by_sid), (name, len(sid2score))
    F[name] = {"model": src, "revision": "", "scores": [float(sid2score[r["source_id"]]) for r in t450]}
p = os.path.join(H, "tpa/tpa_scores_7b.json")
if os.path.exists(p):
    d = json.load(open(p)); put("tpa", dict(zip(d["test_source_ids"], d["score_mean_over_seeds"])), "TPA f35e78a, released features")
p = os.path.join(H, "lumina/lumina_scores_7b.jsonl")
if os.path.exists(p):
    L = [json.loads(l) for l in open(p)]; put("lumina", {r["source_id"]: r["score"] for r in L}, "LUMINA c43ff41, fp16 weights + fp32 outputs")
p = os.path.join(H, "raglens/raglens_fit_main.json")
if os.path.exists(p):
    d = json.load(open(p)); m = json.load(open(os.path.join(H, "raglens/uid_to_ragtruth.json")))
    for setting, name in [("S_llama", "raglens_llama"), ("S_all", "raglens_all")]:
        s = {m[u]["source_id"]: v for u, v, g in zip(d["test_uids"], d[setting]["scores"], d["test_model"]) if g == "llama-2-7b-chat"}
        put(name, s, "RAGLens e10ed58, " + setting)
dets = [k for k in F if k != "responses"]
print("detectors:", dets, flush=True)
json.dump(F, open(os.path.join(out, "scores_x.json"), "w"))
env = dict(os.environ, AUDIT_DIR=AUDIT, OMP_NUM_THREADS="1", PATH=VENV + ":" + os.environ["PATH"])
csvp = os.path.join(out, "in_x.csv")
with open(os.path.join(out, "p_x.json"), "w") as fo, open(os.path.join(out, "p_x.err"), "w") as fe:
    subprocess.run([VENV + "/python", "-I", os.path.join(X, "reanalysis_x.py"), "P", REDEEP, os.path.join(RT, "source_info.jsonl"),
                    os.path.join(out, "scores_x.json"), os.path.join(RT, "response.jsonl"), csvp], stdout=fo, stderr=fe, env=env, check=True)
for d in dets:
    with open(os.path.join(out, "tool_%s.txt" % d), "w") as fo:
        subprocess.run([VENV + "/baseline-increment", "--score", d, "--label", "hallucinated", "--group", "response",
                        "--baselines", "task_type,log_words,n_chunks", "--strata", "task_type", "--perm-strata", "task_type",
                        "--json", os.path.join(out, "tool_%s.json" % d), csvp], stdout=fo, stderr=subprocess.STDOUT, env=env)
print("readout written to", out)
