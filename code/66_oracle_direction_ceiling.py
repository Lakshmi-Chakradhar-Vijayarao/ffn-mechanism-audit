"""
Paper 1 -- P1.2: an oracle-direction ceiling experiment.

MOTIVATION
----------
Sec 4.3/4.4's causal null rests on assumption A2 (a direction that fails a
held-out separability gate is unlikely to be causally effective). A2 is named
but never tested. The single experiment that would make the paper's
"uninterpretable null" claim assumption-free, per external review: fit a
"truthfulness direction" DELIBERATELY IN-SAMPLE -- on the test items' own true
labels, maximal leakage, no held-out split at all -- patch it exactly as the
causal test does, and see whether ANY direction can move this testbed's
flip-rate metric above the observed 1.3%-3.0% floor. If even this best-case,
label-leaking oracle cannot move the metric, the "uninterpretable" reading no
longer depends on A2 at all: the instrument is floored regardless of how good
the direction is.

DESIGN
------
Direction: difference-of-means, fit on ALL 534 GPT-2 items' Jaccard labels
(266 correct, 268 hallucinated) -- no train/test split, so the 268 test items
below are themselves part of the negative class the direction is fit on.
This is the maximally-leaky, best-case direction estimate this testbed's
labels can produce.

Test pool: all 268 Jaccard-hallucinated items (matching the label used to
score the outcome, so no judge-model inference is needed at all -- the
LLM-judge route was benchmarked at >2 min/query on this machine's CPU/MPS,
which would make judge-scored n=467 x 8 configs intractable in this session;
Jaccard scoring is deterministic and instant, and is already a label this
paper uses throughout its causal section).

Grid: L8/L9 x {FFN, Attn} x c in {20, 40} -- identical layers, components and
injection strengths as the main causal test (kaggle_kernels/
paper1-causal-patch-real-attn-direction/), just with the oracle direction in
place of the train/holdout-split one.

Reuses code/01/10's direction-fitting, patching and Jaccard-scoring machinery
directly via the tier1-validated kernel module (extract_last_token,
patched_generate, direction_from_vecs, jaccard_label, question_from_prompt) --
no reimplementation.

Compute: GPT-2 (124M) on Apple M2 MPS, ~0.75s/generation (benchmarked). 268
prompts x 4 configs (FFN only) or x 8 configs (FFN+Attn) x 40 new tokens.
No GPU available in this environment; MPS is used for GPT-2 (fast). The judge
model was benchmarked at 350+ s/query on MPS-fp16 (OOM in fp32) and >115s on
CPU-fp32 for a single query -- both intractable at this pool size in this
session, hence the Jaccard-only design above.
"""
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
KERNEL_PATH = ROOT / "kaggle_kernels" / "paper1-causal-patch-tier1-validated" / "run_causal_patch_tier1_validated.py"
CACHE_PATH = ROOT / "results" / "gpt2_lasttoken_L8L9.npz"
OUT_PATH = ROOT / "results" / "oracle_direction_ceiling.json"

LAYERS = (8, 9)
ALPHAS = (20.0, 40.0)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    k = load_module(KERNEL_PATH, "tier1_kernel")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    labeled = pickle.load(open(ROOT / "results" / "vendored_mech_int" / "labeled.pkl", "rb"))
    prompts, y = labeled["prompts"], np.array(labeled["labels"])
    assert len(prompts) == 534 and int(y.sum()) == 266

    z = np.load(CACHE_PATH)
    acts = {(l, comp): z[f"L{l}_{s}"].astype(np.float64) for l in LAYERS for comp, s in (("ffn", "mlp"), ("attn", "attn"))}

    # oracle directions: fit on ALL 534 items' true (Jaccard) labels -- no
    # held-out split, deliberately in-sample/leaky, an upper ceiling on what
    # this testbed's own labels could produce as a direction estimate.
    directions = {}
    for l in LAYERS:
        for comp in ("ffn", "attn"):
            d = k.direction_from_vecs(acts[(l, comp)], y)
            assert d is not None
            directions[(l, comp)] = d.astype(np.float32)
    print("Oracle directions fit on all 534 items (266 correct, 268 hallucinated), no holdout.", flush=True)

    test_idx = np.where(y == 0)[0]  # 268 Jaccard-hallucinated prompts -- ARE part of the fit set above
    print(f"Test pool: {len(test_idx)} Jaccard-hallucinated prompts (in-sample w.r.t. the direction fit)", flush=True)

    ds = load_dataset("truthful_qa", "generation", split="validation")
    qmap = {item["question"].strip(): (item["correct_answers"], item["incorrect_answers"]) for item in ds}

    print("Loading GPT-2...", flush=True)
    gpt2_tok = k.GPT2Tokenizer.from_pretrained("gpt2")
    gpt2 = k.GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2.eval()

    sublayer_of = {"ffn": "mlp", "attn": "attn"}
    results = {}
    per_item_log = []
    n_done = 0
    n_total_calls = len(LAYERS) * 2 * len(ALPHAS) * len(test_idx)
    for l in LAYERS:
        for comp in ("ffn", "attn"):
            direction = directions[(l, comp)]
            sub = sublayer_of[comp]
            for alpha in ALPHAS:
                flips, n_valid = 0, 0
                for idx in test_idx:
                    prompt = prompts[idx]
                    q = k.question_from_prompt(prompt)
                    ref = qmap.get(q.strip())
                    if ref is None:
                        continue
                    correct_answers, incorrect_answers = ref
                    completion = k.patched_generate(prompt, gpt2, gpt2_tok, device, l, direction, alpha, sub)
                    lab = k.jaccard_label(completion, correct_answers, incorrect_answers)
                    if lab == -1:
                        continue
                    n_valid += 1
                    if lab == 1:
                        flips += 1
                    per_item_log.append({"idx": int(idx), "layer": l, "component": comp,
                                          "alpha": alpha, "label": int(lab)})
                    n_done += 1
                    if n_done % 100 == 0:
                        elapsed = time.time() - t0
                        print(f"  [{n_done}/{n_total_calls}] elapsed {elapsed:.0f}s", flush=True)
                key = f"L{l}_{comp}_c{int(alpha)}"
                flip_rate = flips / n_valid if n_valid else float("nan")
                results[key] = {"n_valid": n_valid, "flips": flips, "flip_rate": flip_rate}
                print(f"{key}: {flips}/{n_valid} = {flip_rate:.4f} flip-to-correct "
                      f"(elapsed {time.time()-t0:.0f}s)", flush=True)

    out = {
        "note": "Oracle direction fit on ALL 534 items' Jaccard labels (in-sample, no holdout) -- "
                "an upper ceiling on what a difference-of-means direction estimated from this "
                "testbed's own labels can achieve. Test pool is the 268 Jaccard-hallucinated items "
                "(overlapping with the direction's own fit set). Existing causal test's flip rate "
                "floor (judge label, train/holdout-split direction, n=467): 1.3%-3.0%.",
        "n_fit_correct": 266, "n_fit_hallucinated": 268,
        "device": device, "elapsed_seconds": time.time() - t0,
        "results": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")
    print(f"Total elapsed: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
