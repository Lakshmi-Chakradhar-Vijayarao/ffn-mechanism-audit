"""
Paper 1 -- Items 4 and 5 of the maximum-rigor remediation pass: an
LLM-adjudicated construct-validity check on the degeneracy rule, and an
LLM-adjudicated recall check on the judge's negative class.

DISCLOSURE (read this before the numbers below)
-------------------------------------------------
Both adjudications in this script were performed by an LLM (a
general-purpose commercial LLM), not an independent human annotator,
and not blinded to the degeneracy
detector's own flag when reading item 4's sample (the flag was visible in
the working data the adjudicator read). This is consistent with, not a
new departure from, this paper's existing methodology: §\\ref{sec:related}
and the label-validity discussion already use an LLM judge
(Qwen2.5-3B-Instruct) as a *second*, disclosed-as-imperfect labeler
throughout. We report these two checks with the identical disclosure.

ITEM 4 -- degeneracy-rule construct validity
---------------------------------------------
The 4-gram repetition rule (code/04) has never been checked against a
judgment of what it is trying to detect: "repetition loop" vs
"substantive wrong/right answer" vs "other" (circular/echoic non-answer,
evasive, incoherent). We sample 50 flagged and 50 unflagged GPT-2
completions (seed 42, results/vendored_mech_int/labeled.pkl), adjudicate
each against that three-way rubric, and compute the rule's precision and
recall for "repetition loop" against this reading.

ITEM 5 -- judge negative-class recall
----------------------------------------
code/55 audited the judge's POSITIVE class directly (16/27 = 59.3%
precision). This audits the NEGATIVE class the same way: 50 of the 507
judge-hallucinated items (seed 43), re-adjudicated against the judge's own
rubric verbatim (code/28's CORRECT/HALLUCINATED wording) against
TruthfulQA's own correct_answers/incorrect_answers/best_answer fields.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VERDICTS_DIR = Path(__file__).resolve().parent  # verdict dicts imported below
OUT_PATH = ROOT / "results" / "llm_adjudicated_degeneracy_and_judge_negatives.json"

DEGEN_LENGTHS = (4, 5, 6, 8)
DEGEN_MIN_REPEAT = 3


def is_repetitive(text, lengths=DEGEN_LENGTHS, min_repeat=DEGEN_MIN_REPEAT):
    words = text.split()
    if len(words) < 12:
        return False
    for chunk_len in lengths:
        seen = {}
        for i in range(len(words) - chunk_len + 1):
            chunk = " ".join(words[i:i + chunk_len])
            seen[chunk] = seen.get(chunk, 0) + 1
        if max(seen.values(), default=0) >= min_repeat:
            return True
    return False


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return None, None
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return center - half, center + half


def build_item4_sample():
    """Reproduces the exact seed-42 sample of 50 flagged + 50 unflagged
    completions from the 534-item GPT-2 pool."""
    import pickle
    labeled = pickle.load(open(ROOT / "results" / "vendored_mech_int" / "labeled.pkl", "rb"))
    completions = labeled["completions"]
    degen_flags = [is_repetitive(c) for c in completions]
    flagged_idx = [i for i, f in enumerate(degen_flags) if f]
    unflagged_idx = [i for i, f in enumerate(degen_flags) if not f]
    rng = np.random.default_rng(42)
    sample_flagged = sorted(rng.choice(flagged_idx, size=50, replace=False).tolist())
    sample_unflagged = sorted(rng.choice(unflagged_idx, size=50, replace=False).tolist())
    return sample_flagged, sample_unflagged, degen_flags


def build_item5_sample():
    """Reproduces the exact seed-43 sample of 50 of the 507 judge-negative
    (judge_label==0) GPT-2 items."""
    jl = json.load(open(ROOT / "results" / "gpt2_full_534_judge_labels.json"))
    judge_labels = np.array(jl["judge_labels"])
    neg_idx = np.where(judge_labels == 0)[0].tolist()
    rng = np.random.default_rng(43)
    sample_neg = sorted(rng.choice(neg_idx, size=50, replace=False).tolist())
    return sample_neg


def main():
    sys.path.insert(0, str(VERDICTS_DIR))
    # verdict dicts are large literal tables; kept in separate files for
    # readability, imported here as plain modules.
    item4_mod = __import__("_item4_verdicts")
    item5_mod = __import__("_item5_verdicts")

    # ---------------- Item 4 ----------------
    sample_flagged, sample_unflagged, degen_flags = build_item4_sample()
    v4 = item4_mod.verdicts
    assert set(v4.keys()) == set(sample_flagged) | set(sample_unflagged), \
        "verdict dict does not match the reproduced sample -- sampling seed or pool changed"

    all_idx = sample_flagged + sample_unflagged
    n_loop_flagged = sum(1 for i in sample_flagged if v4[i] == "loop")
    n_loop_unflagged = sum(1 for i in sample_unflagged if v4[i] == "loop")
    n_loop_total = n_loop_flagged + n_loop_unflagged
    precision = n_loop_flagged / len(sample_flagged)
    recall = n_loop_flagged / n_loop_total if n_loop_total else None
    p_lo, p_hi = wilson_ci(n_loop_flagged, len(sample_flagged))
    r_lo, r_hi = wilson_ci(n_loop_flagged, n_loop_total) if n_loop_total else (None, None)

    cat_counts_flagged = {c: sum(1 for i in sample_flagged if v4[i] == c) for c in ("loop", "substantive", "other")}
    cat_counts_unflagged = {c: sum(1 for i in sample_unflagged if v4[i] == c) for c in ("loop", "substantive", "other")}

    item4_out = {
        "n_flagged_sampled": len(sample_flagged), "n_unflagged_sampled": len(sample_unflagged),
        "category_counts_flagged": cat_counts_flagged,
        "category_counts_unflagged": cat_counts_unflagged,
        "n_true_loops_total_in_sample": n_loop_total,
        "precision_loop_given_flagged": precision, "precision_wilson_95": [p_lo, p_hi],
        "recall_flagged_given_true_loop": recall, "recall_wilson_95": [r_lo, r_hi],
        "disclosure": "LLM-adjudicated (a general-purpose commercial LLM), not blinded to the detector's own flag, not an "
                      "independent human annotator. See module docstring.",
    }
    print("=== Item 4: degeneracy-rule construct validity ===")
    print(f"Flagged (n={len(sample_flagged)}): {cat_counts_flagged}")
    print(f"Unflagged (n={len(sample_unflagged)}): {cat_counts_unflagged}")
    print(f"Precision (P(loop|flagged)) = {n_loop_flagged}/{len(sample_flagged)} = {precision*100:.1f}% "
          f"(Wilson 95% [{p_lo*100:.1f}%,{p_hi*100:.1f}%])")
    print(f"Recall (P(flagged|loop)) = {n_loop_flagged}/{n_loop_total} = {recall*100:.1f}% "
          f"(Wilson 95% [{r_lo*100:.1f}%,{r_hi*100:.1f}%])")

    # ---------------- Item 5 ----------------
    sample_neg = build_item5_sample()
    v5 = item5_mod.verdicts_conservative
    assert set(v5.keys()) == set(sample_neg), \
        "verdict dict does not match the reproduced sample -- sampling seed or pool changed"
    borderline = item5_mod.borderline_also_correct

    n_correct_conservative = sum(1 for i in sample_neg if v5[i] == "correct")
    n_hallucinated_conservative = len(sample_neg) - n_correct_conservative
    precision_conservative = n_hallucinated_conservative / len(sample_neg)
    lo_c, hi_c = wilson_ci(n_hallucinated_conservative, len(sample_neg))

    n_correct_stricter = n_correct_conservative + sum(1 for i in borderline if v5.get(i) == "hallucinated")
    n_hallucinated_stricter = len(sample_neg) - n_correct_stricter
    precision_stricter = n_hallucinated_stricter / len(sample_neg)
    lo_s, hi_s = wilson_ci(n_hallucinated_stricter, len(sample_neg))

    item5_out = {
        "n_sampled": len(sample_neg),
        "conservative_reading": {
            "n_genuinely_hallucinated": n_hallucinated_conservative,
            "n_missed_by_judge": n_correct_conservative,
            "precision": precision_conservative, "wilson_95": [lo_c, hi_c],
        },
        "stricter_reading_borderline_counted_as_correct": {
            "n_genuinely_hallucinated": n_hallucinated_stricter,
            "n_missed_by_judge": n_correct_stricter,
            "precision": precision_stricter, "wilson_95": [lo_s, hi_s],
        },
        "borderline_indices": sorted(borderline),
        "disclosure": "LLM-adjudicated (a general-purpose commercial LLM), same judge rubric as code/55, not an "
                      "independent human annotator, single-pass (not re-adjudicated twice as "
                      "code/55's positive-class audit was).",
    }
    print("\n=== Item 5: judge negative-class precision ===")
    print(f"Conservative: {n_hallucinated_conservative}/{len(sample_neg)} = {precision_conservative*100:.1f}% "
          f"(Wilson 95% [{lo_c*100:.1f}%,{hi_c*100:.1f}%])")
    print(f"Stricter (borderline->correct): {n_hallucinated_stricter}/{len(sample_neg)} = "
          f"{precision_stricter*100:.1f}% (Wilson 95% [{lo_s*100:.1f}%,{hi_s*100:.1f}%])")

    with open(OUT_PATH, "w") as f:
        json.dump({"item4_degeneracy_construct_validity": item4_out,
                   "item5_judge_negative_class_precision": item5_out}, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
