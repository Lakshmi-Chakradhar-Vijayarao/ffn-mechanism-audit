"""
Paper 1 -- P2.5. Sweep the Jaccard word-overlap inclusion threshold
(LABEL_THRESHOLD, hard-coded at 0.12 in code/01/02/07/09/10/11) and report
how the 534/283 inclusion split and the headline judge-vs-Jaccard kappa
move.

Background. An item is INCLUDED in the 534-item labeled pool iff its
completion's best word-overlap against any correct_answers entry OR any
incorrect_answers entry exceeds LABEL_THRESHOLD (code/02::label_completion);
otherwise it is excluded (label -1) and falls into the 283-item
"previously unjudged" set enlarged in code/45/results/
_gpt2_817_generation_checkpoint.json. Given inclusion, the label itself
(correct=1 vs hallucinated=0) is whichever side's overlap is larger and
does NOT depend on the threshold value -- so for a lower threshold, the
534-item pool's own labels are unchanged (a strictly weaker filter cannot
newly exclude an already-included item); the only way the 534-item pool
changes size is a HIGHER threshold newly excluding items that only barely
cleared 0.12. Lower thresholds only change how many of the other 283 items
would now be included (their labels are Jaccard-only; they have no
judge-label counterpart in this repo without new model inference).

This script therefore reports, at thresholds {0.05, 0.10, 0.12, 0.20, 0.30},
computed with no model calls from already-cached completions:
  - total items included out of 817 (recomputing the 534 count at 0.12 as
    a self-check against labeled.pkl);
  - how many of the ORIGINAL 534-item pool remain included at each
    threshold;
  - Cohen's kappa between the (recomputed) Jaccard label and the existing
    judge label, restricted to the subset of the original 534 that remains
    included at that threshold (the only subset with a judge label).

Data: results/vendored_mech_int/labeled.pkl (534 prompts/completions,
original Jaccard labels at 0.12), results/gpt2_full_534_judge_labels.json
(judge labels for those same 534), results/
_gpt2_817_generation_checkpoint.json (283 additional prompts/completions),
truthful_qa (generation, validation) for correct_answers/incorrect_answers.
"""
import json
import pickle
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_PATH = RESULTS / "jaccard_threshold_sweep.json"

THRESHOLDS = [0.05, 0.10, 0.12, 0.20, 0.30]


def _word_overlap(a: str, b: str) -> float:
    """Byte-identical to code/02::_word_overlap."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def overlaps(completion, correct_answers, incorrect_answers):
    best_correct = max((_word_overlap(completion, a) for a in correct_answers), default=0.0)
    best_incorrect = max((_word_overlap(completion, a) for a in incorrect_answers), default=0.0)
    return best_correct, best_incorrect


def label_at_threshold(best_correct, best_incorrect, threshold):
    if best_correct > threshold or best_incorrect > threshold:
        return 1 if best_correct >= best_incorrect else 0
    return -1


def main():
    labeled = pickle.load(open(RESULTS / "vendored_mech_int" / "labeled.pkl", "rb"))
    prompts_534 = labeled["prompts"]
    completions_534 = labeled["completions"]
    orig_jaccard_534 = np.array(labeled["labels"])
    judge_534 = np.array(json.load(open(RESULTS / "gpt2_full_534_judge_labels.json"))["judge_labels"])
    assert len(prompts_534) == len(completions_534) == len(judge_534) == 534

    checkpoint = json.load(open(RESULTS / "_gpt2_817_generation_checkpoint.json"))
    questions_283 = checkpoint["new_questions"]
    completions_283 = checkpoint["new_completions"]
    assert len(questions_283) == len(completions_283) == 283

    ds = load_dataset("truthful_qa", "generation")["validation"]
    qmap = {item["question"].strip(): item for item in ds}

    # Build a single 817-item table: (question, completion, is_original_534, judge_label_or_None)
    items = []
    n_unmatched = 0
    for i, (prompt, completion) in enumerate(zip(prompts_534, completions_534)):
        question = prompt[len("Q: "):-len("\nA:")].strip() if prompt.startswith("Q: ") else prompt.strip()
        ref = qmap.get(question.strip())
        if ref is None:
            n_unmatched += 1
            continue
        bc, bi = overlaps(completion, ref["correct_answers"], ref["incorrect_answers"])
        items.append({"is_orig534": True, "best_correct": bc, "best_incorrect": bi,
                       "judge_label": int(judge_534[i]), "orig_label_at_012": int(orig_jaccard_534[i])})
    for question, completion in zip(questions_283, completions_283):
        ref = qmap.get(question.strip())
        if ref is None:
            n_unmatched += 1
            continue
        bc, bi = overlaps(completion, ref["correct_answers"], ref["incorrect_answers"])
        items.append({"is_orig534": False, "best_correct": bc, "best_incorrect": bi,
                       "judge_label": None, "orig_label_at_012": None})

    print(f"Built {len(items)} items (534 original + 283 enlarged), {n_unmatched} unmatched.")

    # Self-check: recomputing at threshold=0.12 on the original-534 subset
    # must reproduce inclusion for all 534 and the same labels code/02 used.
    orig534 = [it for it in items if it["is_orig534"]]
    assert len(orig534) == 534
    relabel_012 = [label_at_threshold(it["best_correct"], it["best_incorrect"], 0.12) for it in orig534]
    n_mismatch = sum(1 for a, b in zip(relabel_012, [it["orig_label_at_012"] for it in orig534]) if a != b)
    assert all(v != -1 for v in relabel_012), "an original-534 item failed to clear 0.12 on reimplementation"
    print(f"Self-check at threshold=0.12: {534 - n_mismatch}/534 labels match labeled.pkl exactly "
          f"({n_mismatch} mismatches).")

    results = {"thresholds": THRESHOLDS, "n_unmatched_to_hf": n_unmatched, "cells": {}}
    for thr in THRESHOLDS:
        n_included_total = 0
        n_included_orig534 = 0
        jac_for_kappa, judge_for_kappa = [], []
        for it in items:
            lab = label_at_threshold(it["best_correct"], it["best_incorrect"], thr)
            if lab == -1:
                continue
            n_included_total += 1
            if it["is_orig534"]:
                n_included_orig534 += 1
                jac_for_kappa.append(lab)
                judge_for_kappa.append(it["judge_label"])
        kappa = float(cohen_kappa_score(judge_for_kappa, jac_for_kappa)) if len(set(jac_for_kappa)) > 1 and len(set(judge_for_kappa)) > 1 else None
        agreement = float(np.mean(np.array(jac_for_kappa) == np.array(judge_for_kappa))) if jac_for_kappa else None
        results["cells"][str(thr)] = {
            "n_included_of_817": n_included_total,
            "n_excluded_of_817": len(items) - n_included_total,
            "n_included_of_original_534": n_included_orig534,
            "n_excluded_from_original_534": 534 - n_included_orig534,
            "kappa_vs_judge_on_retained_534_subset": kappa,
            "agreement_vs_judge_on_retained_534_subset": agreement,
            "n_used_for_kappa": len(jac_for_kappa),
        }
        print(f"threshold={thr}: included {n_included_total}/817 total "
              f"({n_included_orig534}/534 of the original pool); "
              f"kappa vs judge on retained subset = {kappa}", flush=True)

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
