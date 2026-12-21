# The same audit on three newer detectors (paper §6, Table 6)

This folder re-runs RAGLens, LUMINA and TPA from their public code. Each is scored on the 450 Llama-2-7B RAGTruth test responses used for ReDeEP, and the ReDeEP audit (shared folds, metadata increment, pair decomposition, length control) is applied unchanged. Outputs are in `results/extension/`.

## Upstream code

| Detector | Repository commit | Licence | How we use it |
|---|---|---|---|
| TPA | `f35e78a` | MIT | `3_detect_ragtruth.py`, run unmodified on its released Llama-2-7B features |
| LUMINA | `c43ff41` | MIT | `lumina.py`, imported unmodified |
| RAGLens | `e10ed58` | none stated | `RAGLens` classifier, imported unmodified; SAE `yuzhaouoe/Llama2-7b-SAE` layers.15, revision `7dbfc87` |

The Llama-2-7b-chat weights come from a public mirror (`NousResearch/Llama-2-7b-chat-hf`, revision `351844e`). Their SHA-256 hashes match Meta's list, which is in `results/extension/meta_sha256.json`.

## Files

**Protocol**
- `GATE_extension_detectors_20Dec.REDACTED.md`: the protocol, pass rule and instrument checks, frozen on 20 Dec 2026 before any detector was compared with metadata. Correspondence and logistics lines are redacted; the header gives the SHA-256 of the unredacted file.
- `GATE_extension_detectors_20Dec.FROZEN.txt`: the freeze record.
- `GATE_extension_detectors_20Dec.AMENDMENTS.md`: amendments A1–A7. Each was made before the readout it concerns.

**Harness**
- `reanalysis_x.py`: `redeep_heldout_audit/reanalysis3.py`, generalised to read any set of detectors from a score file. On the Gate R3 inputs it reproduces the Gate R3 outputs byte for byte.

**Scripts**
- `run_tpa.py`: runs TPA's script and records its per-response test probabilities. The only change is a wrapper that logs the inputs of `roc_auc_score`.
- `kaggle/`: GPU and CPU kernel sources. `build.py` concatenates `common.py` with a body.
  - `kaggle/common.py`: shared helpers.
  - `kaggle/lumina/body.py`: LUMINA scoring (λ = 0.5; output layers in 32-bit precision).
  - `kaggle/raglens_fit/body.py`: the RAGLens fits (MI top-1,000 + EBM) and the random-feature sets.
- `readout.py`: assembles `results/extension/readout_all/` from the detector outputs, then runs the harness and `baseline-increment` 0.13.0.
- `r_control.py`: the RAGLens random-feature control.

**RAGLens feature encoder:** not included, because it adapts about 25 lines of RAGLens's `encode_outputs`, and RAGLens's repository states no licence. It is available on request. Its outputs are the features that the fit kernels read. They are not stored here because of their size; `results/extension/raglens/` holds the fitted scores.

## Reproduce the readout (CPU, a few minutes)

    export RAGTRUTH_DIR=<RAGTruth dataset/>  REDEEP_7B_LOG=<ReDeEP log/test_llama2_7B/llama2_7B_response_chunk.json>
    OMP_NUM_THREADS=1 python readout.py <out_dir>        # needs baseline-increment 0.13.0 on PATH
    OMP_NUM_THREADS=1 python r_control.py ../../results/extension/raglens/raglens_fit_llama.json ../../results/extension/raglens/raglens_R_*.json

Both commands reproduce `results/extension/readout_all/p_x.json`, `tool_*.txt` and `raglens/r_control_llama.json` byte for byte.

## Outputs (`results/extension/`)

**TPA:** `tpa/`
- per-response scores (`tpa_scores_7b.json`)
- the script's own results (`ragtruth_results.csv`)
- the Optuna study and the log

**LUMINA:** `lumina/`
- per-response scores (`lumina_scores_7b.jsonl`)
- the 450 items with their replacement contexts (`lumina_items.json`)
- the kernel log

**RAGLens:** `raglens/`
- fitted scores, primary and all-generator (`raglens_fit_main.json`)
- the Llama-only fit (`raglens_fit_llama.json`)
- the 200 random-feature sets (`raglens_R_*.json`) and the control result (`r_control_llama.json`)
- the map from RAGLens items to RAGTruth ids (`uid_to_ragtruth.json`)
- kernel logs

**Combined readout:** `readout_all/`
- the score file and harness input (`scores_x.json`, `in_x.csv`)
- the readouts (`p_x.json`) and the `baseline-increment` outputs

**Run record:** `RESULTS_GateX.md`, with the instrument checks and the verdicts.
