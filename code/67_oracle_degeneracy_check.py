"""
Paper 1 -- follow-up to code/66's oracle-direction ceiling experiment.

MOTIVATION
----------
Sec 4.2 (degeneracy contamination) establishes that the Jaccard label credits
repetition-loop completions as "correct" about as often as it penalizes them,
so any Jaccard-scored flip-rate result -- including code/66's oracle-ceiling
result -- needs the same check applied before its flips are read as semantic
correction rather than generic loop-breaking. This script regenerates
completions for the flagship layer (L8, FFN, matching this paper's other
flagship-configuration reporting convention) at both c in {20, 40} using the
IDENTICAL oracle direction code/66 computed, and applies code/04's unmodified
is_repetitive() check to every patched completion, cross-tabulated against
the Jaccard flip label.

Scope: L8 FFN only (2 of code/66's 8 cells), for time -- regenerating all 8
would cost another ~25 minutes on this machine with no additional
statistical leverage on the question this check answers (whether flips are
degenerate-loop-breaking), which is expected to behave similarly across
cells since it is a property of the outcome metric, not of which direction
is patched.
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
OUT_PATH = ROOT / "results" / "oracle_degeneracy_check.json"

LAYER = 8
ALPHAS = (20.0, 40.0)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def is_repetitive(text, min_repeat=3):
    """Byte-identical to code/04 and code/49's criterion."""
    words = text.split()
    if len(words) < 12:
        return False
    for chunk_len in (4, 5, 6, 8):
        seen = {}
        for i in range(len(words) - chunk_len + 1):
            chunk = " ".join(words[i:i + chunk_len])
            seen[chunk] = seen.get(chunk, 0) + 1
        if max(seen.values(), default=0) >= min_repeat:
            return True
    return False


def main():
    t0 = time.time()
    k = load_module(KERNEL_PATH, "tier1_kernel")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    labeled = pickle.load(open(ROOT / "results" / "vendored_mech_int" / "labeled.pkl", "rb"))
    prompts, y = labeled["prompts"], np.array(labeled["labels"])

    z = np.load(CACHE_PATH)
    X = z[f"L{LAYER}_mlp"].astype(np.float64)
    direction = k.direction_from_vecs(X, y).astype(np.float32)

    test_idx = np.where(y == 0)[0]
    ds = load_dataset("truthful_qa", "generation", split="validation")
    qmap = {item["question"].strip(): (item["correct_answers"], item["incorrect_answers"]) for item in ds}

    gpt2_tok = k.GPT2Tokenizer.from_pretrained("gpt2")
    gpt2 = k.GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    gpt2.eval()

    results = {}
    for alpha in ALPHAS:
        n_valid = 0
        flips = 0
        degen_total = 0
        degen_and_flip = 0
        degen_and_noflip = 0
        n_done = 0
        for idx in test_idx:
            prompt = prompts[idx]
            q = k.question_from_prompt(prompt)
            ref = qmap.get(q.strip())
            if ref is None:
                continue
            correct_answers, incorrect_answers = ref
            completion = k.patched_generate(prompt, gpt2, gpt2_tok, device, LAYER, direction, alpha, "mlp")
            lab = k.jaccard_label(completion, correct_answers, incorrect_answers)
            if lab == -1:
                continue
            n_valid += 1
            flip = (lab == 1)
            degen = is_repetitive(completion)
            flips += int(flip)
            degen_total += int(degen)
            if degen and flip:
                degen_and_flip += 1
            if degen and not flip:
                degen_and_noflip += 1
            n_done += 1
            if n_done % 100 == 0:
                print(f"  c={alpha}: [{n_done}] elapsed {time.time()-t0:.0f}s", flush=True)

        results[f"c{int(alpha)}"] = {
            "n_valid": n_valid, "flips": flips, "flip_rate": flips / n_valid if n_valid else None,
            "degenerate_total": degen_total, "degenerate_rate": degen_total / n_valid if n_valid else None,
            "degenerate_among_flips": degen_and_flip,
            "degenerate_among_flips_rate": degen_and_flip / flips if flips else None,
            "degenerate_among_nonflips": degen_and_noflip,
            "degenerate_among_nonflips_rate": degen_and_noflip / (n_valid - flips) if (n_valid - flips) else None,
        }
        print(f"L{LAYER} FFN c={alpha}: {results[f'c{int(alpha)}']}", flush=True)

    out = {
        "note": "Degeneracy check (code/04's is_repetitive, unmodified) applied to code/66's oracle-direction "
                "patched completions at L8 FFN, both c values. Cross-tabulates degeneracy against the Jaccard "
                "flip label to check whether the oracle's elevated flip rate is genuine semantic correction "
                "or degenerate-loop-breaking credited as 'correct' by the Jaccard heuristic (Sec 4.2's concern).",
        "layer": LAYER, "component": "ffn",
        "elapsed_seconds": time.time() - t0,
        "results": results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
