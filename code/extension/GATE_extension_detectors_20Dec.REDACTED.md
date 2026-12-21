<!-- REDACTED COPY for the public repository. Redactions: correspondence, collaboration and account/logistics lines only; every rule, readout and threshold is unchanged. The unredacted frozen file has SHA-256 bacf8a7bfac211fbf8475b2dec7f90d6e73ce6d924979162617d873e3c070d37 (see GATE_extension_detectors_20Dec.FROZEN.txt). -->
# Gate X (DRAFT, 20 Dec 2026): Paper D's audit applied to RAGLens, LUMINA and TPA

**Status: FROZEN 20 Dec 2026 (see GATE_extension_detectors_20Dec.FROZEN.txt for the SHA-256), before any metadata readout.**
- [Redacted: logistics/correspondence line.]
- At freezing, no per-response score from any of the three detectors had been compared with metadata. TPA's hyperparameter search (train split only) was running; LUMINA and RAGLens kernels were queued or running.
- §9 records the implementation as run. The rules in §4–§5 apply unchanged.

## 1. Question and hypotheses
**Question.** On the same Llama-2-7B RAGTruth test responses, how much does each detector add over task metadata (task type, response length, chunk count)? Both pooled and within each task.

**Hypotheses** (direction stated before any run):
- **H1:** detectors trained on the generating model's internal states keep a within-task advantage over metadata. These are RAGLens (SAE features plus GAM) and TPA (probability attribution plus XGBoost). Expected: both pass P (§4).
- **H2:** training-free LUMINA. No directional prediction. Its own error analysis points to weak summarization scores, so the within-task result is open.

**Why existing data cannot answer it:**
- None of the three papers reports a metadata baseline, a length control, or within-task results on Llama-2-7B's own responses.
- None releases Llama-2-7B per-response scores. Verified 20 Dec: POSITIONING_TABLE_NOTES_20Dec.md.

## 2. Data (unchanged from Paper D)
- **Test set:** ReDeEP's 450 Llama-2-7B test responses, joined to RAGTruth by source_id (450/450 match; labels agree 450/450, as in Gate R3).
- **Metadata model, folds and bootstrap:** identical to D.
  - Gate R: 20 StratifiedKFold seeds; shared bootstrap with rng 12345 and 2,000 resamples.
  - Input file in7.csv.
- **Training data** for trained methods: RAGTruth's official training split only. Never the 450 test responses.
  - **Primary:** Llama-2-7B-chat's own training responses, matching the test generator.
  - **Secondary:** the method's released default, if it differs. Report which.
  - **Open question** for the RAGLens authors: which responses trained their Table 1 Llama-2-7B model?

## 3. Instrument checks (before any metadata readout)
Each implementation must first reproduce its paper's own Llama-2-7B RAGTruth result **in the published setting**, then score the 450 responses.

RAGLens caveat: its released code does not filter RAGTruth by generator, so its published setting most likely covers all six generators' test responses, not Llama-2-7B's own 450. The two pooled values in its paper (0.8413 in Table 1, 0.8806 in Table 2) are unexplained. Reproduce the released setting first, then report the 450-response score separately; it is not expected to equal 0.8413. Ask Sun or the RAGLens authors which response set Table 1 used.

| Method | Published AUROC | Tolerance |
|---|---|---|
| RAGLens | 0.8413 | ±0.02 |
| LUMINA | 0.7646 | ±0.02 |
| TPA | 0.7873 | ±0.02 (5-seed mean) |

- **Inside tolerance:** proceed.
- **Outside tolerance:** treat it as an implementation problem, not a finding. Stop, debug, and if needed ask the method's authors. No metadata readout runs until the method passes or the gap is documented and agreed.
- **Harness check:** the readout pipeline must reproduce D's published LettuceDetect and HHEM values exactly from cached scores (refit increments +0.121 and +0.093; within-task 0.792 and 0.708 after length removal). Status: §8.

**Implementation sources (public code only):**
- **RAGLens:** github.com/gzxiong/RAGLens. SAE yuzhaouoe/Llama2-7b-SAE, layer 15, expansion 32, Top-K 192. Mutual-information feature selection and GAM fitted on the training split only.
- **LUMINA:** github.com/deeplearning-wisc/LUMINA. λ = 0.5, the paper's default. No tuning on RAGTruth.
- **TPA:** github.com/pengqian-lu/TPA. Patched transformers fork as shipped. Optuna as in the paper's Appendix C (5-fold CV on the training split, F1). 5 seeds; score = mean probability.
- **Model:** meta-llama/Llama-2-7b-chat-hf (gated). Teacher-forced on the released responses; no new generations.

## 4. Readouts (identical to D's Gate R3 P and L, per detector)
- **P1:** baseline-increment 0.13.0, exact Gate R2 command, only --score changed.
  - Record the increment, its interval, the permutation p and the primary verdict.
- **P2:** on the 20 shared seeds with the shared bootstrap:
  - d1 (detector − metadata) and d2 (metadata + detector − metadata), per fold and pooled;
  - between-task and within-task pair AUROC;
  - per-task AUROC.
- **L:** within-task pair AUROC after residualising the score on log words within each task, with the regression fitted on training rows only.
- **R (RAGLens only, the analogue of D's random-candidate control).**
  - Within-task pair AUROC of the selected K′ features against 200 random K′-feature sets from the same layer and SAE, each fitted with the same GAM on the training split.
  - Report the percentile, with the 97.5th percentile as the threshold for "beyond random", as in D.
- **Pass, per detector** (D's rule, unchanged), all three of:
  - the tool's increment interval lower bound > 0;
  - the pooled d2 interval excludes 0;
  - the within-task pair AUROC interval lower bound > 0.5.

## 5. Decision rules (fixed at freezing)
| Outcome | What is written |
|---|---|
| RAGLens and TPA pass | "Detectors trained on the generating model's internal states carry a within-task signal beyond metadata that ReDeEP's released score does not." Reported with every number. |
| Both fail | "At n = 450, no internal-state detector tested shows an increment over metadata." Reported with D's power curve. The benchmark-level reading strengthens. |
| One passes | Reported as is, per detector, with no ranking claim beyond the intervals. |
| LUMINA | Reported as is, whatever the outcome. |

- **Every case:** all readouts reported, including failures of the instrument checks.
- **Scope rule:** no comparison of detectors against each other beyond paired intervals on shared folds.

## 6. Order and cost
- **Order:** RAGLens first, then LUMINA (no training, cheapest), then TPA.
- **Compute:**
  - GPU on Kaggle only; no local GPU work.
  - Size each job from a measured 20-response timing run before the full run. Report the expected runtime per stage.
  - Save incrementally.
- **Before any kernel:** the double-check list (dry-test path, resource limits, runtime under 12 h, incremental saves, working monitor).

## 7. [Redacted: correspondence and collaboration logistics.]

## 8. Harness check result (20 Dec 2026): PASSED

**Setup:** baseline-increment 0.13.0 in a clean venv; the cached Gate R3 inputs (ReDeEP release log, RAGTruth source_info and response files, ragtruth_finetuned_scores.json).

**Results:**
- reanalysis3.py P reproduces results/gate_r3/r3_P2_L.json exactly: 105 values, 0 differences, 21 s on CPU.
- The tool, with the exact Gate R2 command:
  - LettuceDetect +0.121 [+0.082, +0.159] PASS;
  - HHEM +0.093 [+0.057, +0.128] PASS.

  Both are the published values.
- extension/reanalysis_x.py (detectors read from the score file) gives byte-identical JSON and CSV to reanalysis3.py on the same inputs.

**Format for a new detector's score file:**
```
{"responses": [{"id", "source_id", "model"}, ...],
 "<detector>": {"model": ..., "revision": ..., "scores": [...]}}
```
The scores list is aligned to "responses" and must include the llama-2-7b-chat response for each of the 450 sources. Higher score = more likely hallucinated.

## 9. Implementation as run (fixed at freezing, 20 Dec 2026)

**Common.**
- Llama-2-7b-chat weights: NousResearch/Llama-2-7b-chat-hf rev 351844e. Both safetensors shards and tokenizer.model are checked in-kernel against the SHA-256 that meta-llama lists (as in Gate 13B); the kernel exits on mismatch.
- Chat template: the NousResearch mirror ships none. Meta's Llama-2 chat template is set explicitly (text in extension/kaggle/common.py).
- RAGTruth: ParticleMedia/RAGTruth commit c103204; response.jsonl and source_info.jsonl SHA-256 checked in-kernel.
- Kaggle 2xT4 (GPU) and Kaggle CPU; local CPU only for TPA (XGBoost) and the readouts.
- Code and logs: code/extension/ (kernel sources), results/extension/ (outputs).

**TPA.**
- Released per-token features for llama-2-7b-chat (repo commit f35e78a, code/attribution_results). Their test split = the 450 (450/450 source_ids, labels agree 450/450); their train split = Llama-2-7B's 2,515 RAGTruth train responses.
- 3_detect_ragtruth.py run unmodified (Strategy A: 50-trial Optuna on train, 5-fold CV, F1; 5 outer seeds x 5 members). Per-response score = mean over the 5 outer seeds of the soft-voted probability.
- Feature extraction is theirs, not re-run (no GPU step). Deviation: numpy 2.1.3 instead of 2.0.2 (no Python 3.13 wheel).
- Instrument check: mean AUROC over the 5 seeds vs 0.7873 +/- 0.02.

**LUMINA.**
- lumina.py at commit c43ff41, unmodified. lambda = 0.5, cosine kernel, top-100 MMD. Response score = mean token score (paper Eq. 2).
- Prompt = RAGTruth's original prompt for the source (the prompt the response was generated from). d' = the documents of another test source of the same task, drawn once (numpy default_rng(20261220)), swapped in the prompt string (passages for QA, article for Summary, the structured data for Data2txt; found exactly once in all 450 prompts).
- fp16 on 2xT4 (paper: one H100; dtype not stated).
- Instrument check: AUROC on the 450 vs 0.7646 +/- 0.02 (the paper's Llama2-7B RAGTruth setting is the model's own responses).

**RAGLens.**
- RAGLens commit e10ed58; its RAGTruth files (6 generators: 15,090 train, 2,700 test; SHA-256 checked); SAE yuzhaouoe/Llama2-7b-SAE layers.15 rev 7dbfc87 (SHA-256 checked); max-pooled SAE pre-activations over the answer span (their encode_outputs); MI top-1000 (n_bins 50) + EBM with their defaults, via their RAGLens class unmodified (fit from saved features).
- Two exact-equivalence speed changes in encoding (model truncated after layer 15; SAE applied to answer tokens only, chunked). Each kernel's pilot compares against their own encode_outputs on 3 items and stops if max |diff| > 0.002 x max |feature|.
- dtype: bf16 (their setting) if it runs on T4 and projects < 9 h; otherwise fp16. Recorded in pilot_A.json / pilot_B.json.
- Settings fitted:
  - **S_all:** all 15,090 train -> 2,700 test (released default, all generators);
  - **S_task_*:** each subtask's train -> test;
  - **S_llama:** Llama-2-7B's 2,515 train -> test.
- **Instrument checks:**
  - S_all on all 2,700 vs Table 2's RAGTruth->RAGTruth 0.8806 +/- 0.02;
  - S_task diagonals vs 0.8191 / 0.8835 / 0.8454 +/- 0.02.
  - Reported, not a pass condition: S_all and S_llama on the 450 next to Table 1's 0.8413. This tests the reading that Table 1 is the 450 and Table 2 all generators.
- **Audit scores:** primary = S_llama on the 450 (train and test from the same generator, as for TPA); secondary = S_all on the 450.
- **R control:** 200 random 1,000-feature sets from the same SAE (numpy default_rng(1000 + r), r = 0..199), each run through the same MI + EBM fit on S_llama's training rows. The statistic is the within-task pair AUROC on the 450 (point estimate). The primary score's within-task AUROC is reported as a percentile of the 200; "beyond random" requires it to exceed the 97.5th percentile.

**Readouts.**
- One score file with detectors tpa, lumina, raglens_llama, raglens_all through extension/reanalysis_x.py P (20 seeds, bootstrap rng 12345, 2,000 resamples), then baseline-increment 0.13.0 per detector column with the exact Gate R2 command.
- The §4 pass rule is applied per detector; RAGLens's verdict uses the primary score; the secondary is reported.
