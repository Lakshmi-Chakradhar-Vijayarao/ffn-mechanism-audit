"""Gate SB, instrument check I1 inputs: 30 fixed RAGTruth test responses with their saved reference scores.
Rows are every 90th response of the test split (offset 45), moved forward by one if the input would be truncated
(> 4096 tokens for either detector's cap), so I1 compares like with like.
Writes i1_inputs.json (copied next to each score.py). Run with the ragtruth-detectors venv python."""
import json, os, sys
from transformers import AutoTokenizer
ROOT = os.path.expanduser("~/Desktop/decision-point")
sc = json.load(open(f"{ROOT}/h1/results/ragtruth_finetuned_scores.json"))
src = {json.loads(l)["source_id"]: json.loads(l) for l in open(f"{ROOT}/.external/ragtruth/dataset/source_info.jsonl")}
resp = [r for r in (json.loads(l) for l in open(f"{ROOT}/.external/ragtruth/dataset/response.jsonl")) if r["split"] == "test"]
assert [x["id"] for x in sc["responses"]] == [r["id"] for r in resp]
tok = AutoTokenizer.from_pretrained("KRLabsOrg/lettucedect-base-modernbert-en-v1", revision=sc["lettucedetect"]["revision"])
t5 = AutoTokenizer.from_pretrained("google/flan-t5-base")
rows, used = [], set()
for k in range(30):
    i = 45 + 90 * k
    while True:
        p = src[resp[i]["source_id"]]["prompt"]; a = resp[i]["response"]
        n1 = len(tok(p, a)["input_ids"]); n2 = len(t5("<pad> Determine if the hypothesis is true given the premise?\n\nPremise: %s\n\nHypothesis: %s" % (p, a))["input_ids"])
        if n1 <= 4096 and n2 <= 4096 and i not in used: break
        i += 1
    used.add(i)
    rows.append({"test_index": i, "id": resp[i]["id"], "task_type": src[resp[i]["source_id"]]["task_type"], "prompt": p, "response": a,
                 "ref_lettucedetect": sc["lettucedetect"]["scores"][i], "ref_hhem": sc["hhem"]["scores"][i]})
out = {"source": "RAGTruth test split, scores from decision-point/h1/results/ragtruth_finetuned_scores.json",
       "revisions": {"lettucedetect": sc["lettucedetect"]["revision"], "hhem": sc["hhem"]["revision"]}, "rows": rows}
for d in ("kernel_lettucedetect", "kernel_hhem"):
    json.dump(out, open(os.path.join(sys.argv[1], d, "i1_inputs.json"), "w"))
print([r["task_type"] for r in rows]); print(sum(len(json.dumps(r)) for r in rows), "bytes")
