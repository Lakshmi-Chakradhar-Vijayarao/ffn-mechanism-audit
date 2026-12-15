# ReDeEP released-artifact audit

All scripts read only ReDeEP's released per-chunk scores (`log/test_llama2_7B/llama2_7B_response_chunk.json`, commit 4d08191) and RAGTruth's `dataset/source_info.jsonl`. They need no GPU and no model inference. `explore.py`, `explore_ci.py` and `shortcut_perfold.py` import `audit.py` from this folder.

| Script | Output | What it computes |
|---|---|---|
| `audit.py` | `results/redeep_heldout_audit.json` | Reimplements `chunk_level_reg.py`: reproduces 0.7472542667509481. Re-ranks heads/layers and scaling inside 5-fold CV grouped by response (20 seeds): held-out 0.739 (CI 0.69–0.79), optimism 0.008; counts re-chosen 0.718; random heads/layers 0.670; pooled-CV metadata shortcuts. |
| `explore.py` | `results/redeep_within_task.json` | Held-out AUROC within each task (Data2txt 0.41, QA 0.58, Summary 0.63; 20 seeds) and the increment of ReDeEP's held-out score over task type + length + chunk count (0.721 → 0.730, pooled). Exploratory, not pre-registered. |
| `explore_ci.py` | `results/redeep_within_task_ci.json` | Within-task bootstrap CIs (seed 0) and the AUROC of each response's task-mean score (0.710). |
| `shortcut_perfold.py` | `results/redeep_shortcuts_perfold.json` | Metadata shortcuts and the increment, pooled vs per-fold AUROC, plus closed-form task-only AUROCs (data-to-text flag 0.712). |

Usage (each script):

    python -I <script>.py <llama2_7B_response_chunk.json> <source_info.jsonl> > ../../results/<output>.json

**Correction.** Earlier versions reported 0.668 for a cross-validated task-type indicator (`audit.py`, `shortcut_auc.task_type`). That value is biased low. Pooling out-of-fold predictions of a coarse predictor mixes fold-specific fitted rates, and each fold's rate excludes its own test items, so the rates run against the test labels. The per-fold value is 0.694, and the exact no-fit value is 0.712 (`shortcut_perfold.py`). `audit.py` is unchanged so that its output still matches earlier versions.
