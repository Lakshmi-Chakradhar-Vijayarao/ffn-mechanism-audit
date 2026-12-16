# ReDeEP on Llama-2-13B (re-scored)

Decision rules were fixed before any GPU run (`GATE_redeep_13B_15Dec.md`, pushed before the run).

| File | What it is |
|---|---|
| `check_7b.py` | Step 0: compares our Llama-2-7B re-scoring (`results/redeep_13b/scores_7B.jsonl`) with ReDeEP's released per-chunk scores (spans, per-layer Spearman, head-score agreement, response AUROC). Output `results/redeep_13b/step0_7B_check.json`. |
| `step12_13b.py` | Steps 1–2: in-sample reproduction with the published 13B setting (9 heads, 3 layers, beta 1.8) and the held-out comparison with metadata, using `../redeep_heldout_audit/audit.py` and `paired_ci.py` with 13B settings. Output `results/redeep_13b/step12_13B.json`. |

`results/redeep_13b/scores_7B.jsonl` and `scores_13B.jsonl` are our per-chunk scores on RAGTruth's 450 test responses for each model (RAGTruth records, MIT licence, Particle Media; Niu et al. 2024), in the same layout as ReDeEP's released 7B file. Results: step 0 passed (7B AUROC 0.7470 vs released 0.7473); 13B in-sample 0.798 vs published 0.824 (outside the ±0.02 window, so the 13B numbers describe our scores); held-out detector minus metadata −0.052 [−0.094, −0.010] (pre-registered run).

The GPU scorer (forward-hook re-implementation of ReDeEP's `chunk_level_detect.py`) and its CPU equivalence test include helper functions copied from ReDeEP's repository, which carries no licence. They are not in this repository; they are available on request and will be added if the original authors permit.
