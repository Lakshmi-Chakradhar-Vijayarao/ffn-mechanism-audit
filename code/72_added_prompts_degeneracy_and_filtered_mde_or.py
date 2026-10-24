"""
Paper 1 -- Item 9 of the maximum-rigor remediation pass: two quick,
previously-disclosed-as-missing checks.

(A) Degeneracy check on the 283 prompts added in the pool-enlargement
experiment (Sec 4.1/ceiling). Sec 4.2 explicitly names this an unmeasured
gap: "the 283 prompts added in Sec 4.1 were never themselves degeneracy-
checked, so the n=750 causal run inherits an unmeasured rate on its added
prompts." This applies the paper's own unmodified degeneracy rule
(code/04) to those 283 completions, cached in
results/_gpt2_817_generation_checkpoint.json ("new_completions", written
by code/45 during the pool-enlargement run).

(B) The minimum detectable odds ratio (MDE-OR) for the degeneracy-
filtered causal test (Sec 4.2's n=107 non-degenerate subset of the n=228
scaled test). Checklist item 7 demands MDE-OR be reported alongside any
McNemar null, and Sec 4.2 reports the filtered test's McNemar p-values
without it -- the one place in the paper item 7's own requirement is not
applied to itself. MDE-OR is computed by the same exact-binomial
convention as every other MDE-OR in this paper (smallest number of
"wins" k out of n discordant pairs such that the one-sided exact binomial
test against p=0.5 clears alpha=0.05; MDE-OR = k/(n-k)) -- verified
against three already-published MDE-OR values in this paper's audit
history (n=17 -> 3.25, n=15 -> 4.00, n=9 -> 8.00, all reproduced exactly
by this same function) before being applied to the filtered test's own
counts.
"""
import json
import math
from pathlib import Path

from scipy.stats import binom

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results" / "added_prompts_degeneracy_and_filtered_mde_or.json"

DEGEN_LENGTHS = (4, 5, 6, 8)
DEGEN_MIN_REPEAT = 3


def is_repetitive(text, lengths=DEGEN_LENGTHS, min_repeat=DEGEN_MIN_REPEAT):
    """Byte-identical to code/04_degeneration_check.py's is_repetitive."""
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
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return center - half, center + half


def mde_or(n_discordant, alpha=0.05):
    """Smallest odds ratio an exact one-sided binomial McNemar test on
    `n_discordant` discordant pairs could call significant at `alpha`:
    the smallest k (out of n) with P(Binom(n,0.5) >= k) <= alpha, then
    MDE-OR = k / (n - k). Verified below against three already-published
    values in this paper's own audit history before use."""
    if n_discordant == 0:
        return None, None
    k_star = None
    for k in range(n_discordant, -1, -1):
        p = binom.sf(k - 1, n_discordant, 0.5)
        if p <= alpha:
            k_star = k
        else:
            break
    if k_star is None or k_star >= n_discordant:
        return None, k_star
    return k_star / (n_discordant - k_star), k_star


def self_check():
    """Cross-check mde_or against three values VERSION_2.0_MEGA_REVIEW.md
    reports as independently reproduced/exact for this paper's other
    causal-test configurations, at n_discordant in {17, 15, 9}."""
    checks = {17: 3.25, 15: 4.00, 9: 8.00}
    for n, expected in checks.items():
        got, _ = mde_or(n)
        assert abs(got - expected) < 1e-9, f"mde_or({n})={got}, expected {expected}"
    print("Self-check OK: mde_or reproduces 3 known published values "
          "(n=17->3.25, n=15->4.00, n=9->8.00).", flush=True)


def main():
    self_check()

    # ---- (A) degeneracy check on the 283 added prompts ----
    ckpt_path = ROOT / "results" / "_gpt2_817_generation_checkpoint.json"
    with open(ckpt_path) as f:
        ckpt = json.load(f)
    completions_283 = ckpt["new_completions"]
    assert len(completions_283) == 283
    flags = [is_repetitive(c) for c in completions_283]
    k_degen, n_degen = sum(flags), len(flags)
    lo, hi = wilson_ci(k_degen, n_degen)
    print(f"\n(A) 283 added prompts: {k_degen}/{n_degen} = {k_degen/n_degen*100:.1f}% degenerate "
          f"(Wilson 95% CI [{lo*100:.1f}%, {hi*100:.1f}%])", flush=True)
    print("    Compare: 286/534 = 53.6% on the original pool (code/04/49).", flush=True)

    part_a = {
        "n": n_degen, "n_degenerate": k_degen, "rate": k_degen / n_degen,
        "wilson_ci_95": [lo, hi],
        "comparison_original_534_pool_rate": 286 / 534,
        "note": "These 283 items were pre-selected for near-zero Jaccard overlap with all "
                "reference answers (the LABEL_THRESHOLD=0.12 exclusion rule), which is why a "
                "higher degeneracy rate here than on the original pool is expected, not anomalous: "
                "vacuous/repetitive completions are exactly the kind that fail to clear any "
                "word-overlap threshold against either reference set.",
    }

    # ---- (B) MDE-OR for the degeneracy-filtered causal test (n=107) ----
    filtered = json.load(open(ROOT / "results" / "ffn_causal_patch_scaled_degeneration_filtered.json"))
    unfiltered = json.load(open(ROOT / "results" / "ffn_causal_patch_scaled_results.json"))

    part_b = {"filtered_n107": {}, "unfiltered_n228": {}}
    print("\n(B) MDE-OR, degeneracy-filtered (n=107) vs unfiltered (n=228):", flush=True)
    for key, cell in filtered["summary_filtered"].items():
        b, c = cell["mcnemar_b"], cell["mcnemar_c"]
        n_disc = b + c
        mde, kstar = mde_or(n_disc)
        part_b["filtered_n107"][key] = {"b": b, "c": c, "n_discordant": n_disc,
                                         "mde_or": mde, "mcnemar_p": cell["mcnemar_p"]}
        print(f"  filtered  {key}: b={b} c={c} n_discordant={n_disc:2d}  MDE-OR={mde:.3f}  "
              f"(McNemar p={cell['mcnemar_p']:.4f})", flush=True)
    for key, cell in unfiltered["summary"].items():
        b = cell["mcnemar_discordant_b_found_only"]
        c = cell["mcnemar_discordant_c_random_only"]
        n_disc = b + c
        mde, kstar = mde_or(n_disc)
        part_b["unfiltered_n228"][key] = {"b": b, "c": c, "n_discordant": n_disc,
                                           "mde_or": mde, "mcnemar_p": cell["mcnemar_exact_p"]}
        print(f"  unfilterd {key}: b={b} c={c} n_discordant={n_disc:2d}  MDE-OR={mde:.3f}  "
              f"(McNemar p={cell['mcnemar_exact_p']:.4f})", flush=True)

    out = {"part_a_added_prompts_degeneracy": part_a, "part_b_filtered_vs_unfiltered_mde_or": part_b}
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
