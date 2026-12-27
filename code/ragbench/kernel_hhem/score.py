"""Gate SB scoring kernel, detector: hhem
Frozen gate: GATE_second_benchmark_27Dec.md (sections 4 and 5). Scores every RAGBench test response (12 subsets).

Input form (same for both detectors): the RAGTruth QA prompt template filled with the RAGBench question and the
documents in dataset order (numbered passages); answer = the response. Score definition, as in
decision-point/h1/21_rescore_finetuned.py:
#   HHEM-2.1-open: response score = 1 - consistency(premise = prompt, hypothesis = response), the model's own predict().
#   HHEM has no stated context limit; a premise whose formatted prompt exceeds CAP tokens is cut from its tail (answer kept).
Steps: (1) I1 check on 30 fixed RAGTruth responses, stop if any score differs by more than 0.01 from the saved one;
(2) score all rows, append to a jsonl every 100 rows, resume on restart; (3) write the final scores file.

Usage: python score.py [--out DIR] [--data-dir DIR_WITH_PARQUETS] [--dry] [--stub] [--device cuda|cpu]
                       [--accept-rank-i1]
  --dry   : 5 RAGBench rows (first 5 of covidqa) plus the I1 rows; output files get a _dry suffix
  --stub  : no model, hash-based fake scorer (plumbing test only; I1 is skipped)
  --accept-rank-i1 : continue if I1 differs by > 0.01 but Spearman >= 0.99 (the gate's fallback; the author decides)
"""
import argparse, hashlib, json, os, sys, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

DET = "hhem"
HERE = Path(__file__).resolve().parent
SUBS = "covidqa cuad delucionqa emanual expertqa finqa hagrid hotpotqa msmarco pubmedqa tatqa techqa".split()
URL = "https://huggingface.co/api/datasets/galileo-ai/ragbench/parquet/{s}/test/0.parquet"
SHA256 = {
    "covidqa": "25bc50f064a0b1de82d97eef2b7d7a71b5e2364522f3622ba947a61763f94174",
    "cuad": "37c52fd2b9282b572289c2d42f66fd2fce2b7cf187fe8b3c22f2e90c4b866545",
    "delucionqa": "6d20b87a323a5b1435b8b37ceb18ff90a0eb5b99358bf0c80397b222ac902bda",
    "emanual": "ba6164b48ec0792f9072f952af60062a14d1412dd472ddf08bd50b7006fc4504",
    "expertqa": "30bb2eee7d013356e247ec1a3130b35461c68c843b3660984defafe96ca4de42",
    "finqa": "b55bd373741fbe65933191690267421183f898c8253f5db2a4a4703360ecf94d",
    "hagrid": "a047dc86a2cdb16ddbf7f7f20e8b8219c7f0c3951ec947ca63cbb9388cece349",
    "hotpotqa": "e8fe09d4a8a7979f9417c5c248991e8f162012f4b1e54177b96de14b35eaa502",
    "msmarco": "cb0d7d2cc4191df8d960512a127fec6675f1aadc7da832e504ac5982a94a2b7f",
    "pubmedqa": "8b59334cef14adbc36e199179512dc7803d0560c0a707ce4ae0e094cf683c38d",
    "tatqa": "136d245b28fc6381abe00946ca1f7cab5f3d64ba1847e49e54a2585ec0ec4dab",
    "techqa": "426f360d12b5d3589b66293c3417d3686a9d69eba3e82938e93d3e1545681264",
}
CAP = 4096  # token cap for both detectors; inputs above it are truncated from the tail of the context and counted
CHUNK = 100
NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
MODEL, REVISION = "vectara/hallucination_evaluation_model", "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"  # same revision as the RAGTruth run
SCORE_DEF = "1 - consistency"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_prompt(question, docs):
    """RAGTruth QA prompt layout (question first, numbered passages, closing instruction, 'output:')."""
    docs = [str(d) for d in list(docs)]
    w = NUMW.get(len(docs), str(len(docs)))
    body = "\n\n".join(f"passage {i + 1}:{d}" for i, d in enumerate(docs))
    return ("Briefly answer the following question:\n" + str(question or "") +
            "\nBear in mind that your response should be strictly based on the following " + w + " passages:\n" + body +
            "\n\nIn case the passages do not contain the necessary information to answer the question, please reply with: "
            "\"Unable to answer based on given passages.\"\noutput:")


class Scorer:
    name = "hhem"
    TOKEN_BUDGET = 8192  # padded tokens per forward pass; batch size = min(8, TOKEN_BUDGET // longest)
    def __init__(self, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.m = AutoModelForSequenceClassification.from_pretrained(MODEL, trust_remote_code=True, revision=REVISION).eval()
        self.m.to(self.device)
        self.tok = self.m.tokenzier  # (sic) attribute name in the model's code
        self.template = self.m.prompt

    def prepare(self, prompt, answer):
        """Return (premise, truncated, n_tokens_untruncated). Cuts the premise tail so the formatted prompt fits CAP."""
        full = len(self.tok(self.template.format(text1=prompt, text2=answer))["input_ids"])
        if full <= CAP:
            return prompt, False, full
        overhead = len(self.tok(self.template.format(text1="", text2=answer))["input_ids"])
        budget = max(CAP - overhead, 0)
        if budget == 0:
            return "", True, full
        enc = self.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        cut = enc["offset_mapping"][min(budget, len(enc["input_ids"])) - 1][1]
        return prompt[:cut], True, full

    def run(self, pairs):
        torch = self.torch
        with torch.no_grad():
            return [float(v) for v in self.m.predict(pairs)]

    def score_batch(self, items):
        prep = [self.prepare(p, a) for p, a in items]
        lens = [min(x[2], CAP) for x in prep]
        order = sorted(range(len(items)), key=lambda i: lens[i])
        scores = [None] * len(items)
        i = 0
        while i < len(order):
            bs = max(1, min(8, self.TOKEN_BUDGET // max(lens[order[min(i + 7, len(order) - 1)]], 1)))
            ids = order[i:i + bs]
            pairs = [(prep[j][0], items[j][1]) for j in ids]
            try:
                vals = self.run(pairs)
            except Exception as e:
                if "out of memory" in str(e).lower() and self.device.type == "cuda":
                    self.torch.cuda.empty_cache()
                    vals = []
                    for pr in pairs:
                        try:
                            vals += self.run([pr])
                        except Exception as e2:
                            print("score error:", repr(e2)[:200], flush=True); self.torch.cuda.empty_cache(); vals.append(None)
                else:
                    print("score error:", repr(e)[:200], flush=True)
                    vals = [None] * len(ids)
            for j, v in zip(ids, vals):
                scores[j] = v
            i += len(ids)
        return [((None if s is None else 1.0 - s), prep[j][1], prep[j][2]) for j, s in enumerate(scores)]


class Stub:
    """Plumbing test only: deterministic fake scores, a fake token count from the text length."""
    name = "stub"
    def score_batch(self, items):
        out = []
        for prompt, answer in items:
            h = int(hashlib.md5((prompt[:200] + answer).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            n = len(prompt.split()) + len(answer.split())
            out.append((h, n > CAP, n))
        return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get_parquet(s, data_dir):
    p = Path(data_dir) / f"{s}.parquet"
    if not p.exists():
        log("downloading", s)
        for attempt in range(4):
            try:
                req = urllib.request.Request(URL.format(s=s), headers={"User-Agent": "gate-sb-kernel"})
                with urllib.request.urlopen(req, timeout=300) as r, open(p, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                break
            except Exception as e:
                log("download failed", s, attempt, repr(e)); time.sleep(5 * (attempt + 1))
        else:
            sys.exit(f"STOP: could not download {s}")
    got = sha256(p)
    if got != SHA256[s]:
        sys.exit(f"STOP: {s}.parquet sha256 {got} differs from the Step 0 file {SHA256[s]}; the data changed, do not score.")
    return p


def run_i1(scorer, args):
    d = json.load(open(HERE / "i1_inputs.json"))
    ref_key = "ref_" + DET
    log("I1: scoring", len(d["rows"]), "fixed RAGTruth responses")
    res = scorer.score_batch([(r["prompt"], r["response"]) for r in d["rows"]])
    new = np.array([x[0] for x in res]); ref = np.array([r[ref_key] for r in d["rows"]])
    diff = np.abs(new - ref)
    from scipy.stats import spearmanr
    rho = float(spearmanr(new, ref)[0])
    info = {"n": len(ref), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()), "spearman": rho,
            "n_truncated": int(sum(x[1] for x in res)), "pass": bool(diff.max() <= 0.01)}
    log("I1 result", json.dumps(info))
    if not info["pass"]:
        for r, a, b in zip(d["rows"], new, ref):
            if abs(a - b) > 0.01:
                log("  I1 mismatch", r["id"], "new", round(float(a), 4), "saved", round(float(b), 4))
        if args.accept_rank_i1 and rho >= 0.99:
            log("I1: scores differ by > 0.01 but Spearman >= 0.99 and --accept-rank-i1 was given; continuing. Report this.")
            info["accepted_by_rank_rule"] = True
        else:
            sys.exit("STOP (gate instrument check I1 failed): a re-scored RAGTruth response differs from the saved score by "
                     f"more than 0.01 (max {info['max_abs_diff']:.4f}, Spearman {rho:.4f}). Do not score RAGBench. "
                     "The gate allows a rank-only comparison if Spearman >= 0.99; rerun with --accept-rank-i1 only on the author's decision.")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else str(HERE / "out"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--accept-rank-i1", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir) if args.data_dir else out / "ragbench_parquet"
    data_dir.mkdir(parents=True, exist_ok=True)
    suf = "_dry" if args.dry else ""
    jl = out / f"scores_{DET}{suf}.jsonl"; final = out / f"scores_{DET}{suf}.json"

    if args.stub:
        scorer = Stub(); i1 = {"skipped": "stub scorer"}
    else:
        scorer = Scorer(args.device)
        i1 = run_i1(scorer, args)

    # load data (question, documents, response, id) for all subsets
    subs = ["covidqa"] if args.dry else SUBS
    frames = {}
    for s in subs:
        p = get_parquet(s, data_dir)
        d = pd.read_parquet(p, columns=["id", "question", "documents", "response"])
        frames[s] = d.head(5) if args.dry else d
    total = sum(len(d) for d in frames.values())
    done = set()
    if jl.exists():
        for line in open(jl):
            try:
                r = json.loads(line); done.add((r["subset"], int(r["row"])))
            except Exception:
                pass  # a torn last line from a killed run; the row is rescored
    log(f"{DET}: {total} rows, {len(done)} already done (resume)", "device:", getattr(scorer, "device", "stub"))

    t0 = time.time(); n_new = 0; times = []
    with open(jl, "a") as fh:
        for s in subs:
            d = frames[s]
            todo = [i for i in range(len(d)) if (s, i) not in done]
            for c in range(0, len(todo), CHUNK):
                idx = todo[c:c + CHUNK]
                tc = time.time()
                items = [(build_prompt(d["question"].iloc[i], d["documents"].iloc[i]), str(d["response"].iloc[i] or "")) for i in idx]
                res = scorer.score_batch(items)
                for i, (sc, trunc, ntok) in zip(idx, res):
                    fh.write(json.dumps({"subset": s, "row": int(i), "id": str(d["id"].iloc[i]), "score": sc, "truncated": bool(trunc), "n_tokens": int(ntok)}) + "\n")
                fh.flush(); os.fsync(fh.fileno())
                n_new += len(idx); times.append(time.time() - tc)
                rate = n_new / (time.time() - t0)
                left = total - len(done) - n_new
                log(f"{s}: +{len(idx)} rows in {times[-1]:.1f}s ({times[-1] / len(idx):.3f} s/row); "
                    f"done {len(done) + n_new}/{total}; ETA {left / rate / 60:.1f} min (overall mean rate, subsets differ in length)")

    # final file keyed by "subset|row|id": RAGBench ids repeat (same question, two generators)
    rows = {}
    for line in open(jl):
        r = json.loads(line); rows[f"{r['subset']}|{r['row']}|{r['id']}"] = {"score": r["score"], "truncated": r["truncated"], "n_tokens": r["n_tokens"]}
    if len(rows) != total:
        sys.exit(f"STOP: {len(rows)} scored rows in the jsonl but {total} expected")
    trunc = {s: int(sum(v["truncated"] for k, v in rows.items() if k.startswith(s + "|"))) for s in subs}
    n_err = int(sum(v["score"] is None for v in rows.values()))
    meta = {"detector": DET, "gate": "GATE_second_benchmark_27Dec.md", "score": SCORE_DEF, "cap_tokens": CAP, "n_rows": total,
            "n_truncated": int(sum(trunc.values())), "truncated_by_subset": trunc, "n_score_errors": n_err, "i1": i1,
            "wall_seconds_this_run": time.time() - t0, "rows_scored_this_run": n_new, "dry": bool(args.dry),
            "stub": bool(args.stub), "key": "subset|row|id (row = position in the subset parquet; ids repeat across generators)", "model": MODEL, "revision": REVISION}
    json.dump({"meta": meta, "scores": rows}, open(final, "w"))
    log("wrote", final, "| truncated", meta["n_truncated"], "| errors", n_err)


if __name__ == "__main__":
    main()
