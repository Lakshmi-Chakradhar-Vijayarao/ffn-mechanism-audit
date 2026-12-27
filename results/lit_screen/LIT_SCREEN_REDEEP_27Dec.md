# Literature screen: papers citing ReDeEP that report or re-implement it

Date run: 27 Dec 2026. Source: Semantic Scholar citations of ReDeEP (Sun et al., ICLR 2025, arXiv 2410.11414), pulled 27 Dec 2026.
Inputs saved next to this file: `LIT_SCREEN_REDEEP_27Dec_cites.jsonl` (all 166 citing records with citation contexts), `LIT_SCREEN_REDEEP_27Dec_hits.json` (32 papers whose contexts matched baseline/re-run/compare keywords or methodology intent).
This replaces the unsaved 15 Dec screen (160 citing, 13 identified, 12 read).

## Screen rule

1. All 166 citing records. Two are the author's own (Zenodo 25340472, the ReDeEP audit; 25340589, the patching-null paper) and were excluded. Five pairs are duplicate records of one paper (TPA = SPAD, 2512.07515; 2512.11614 x2; 2608.07531 x2; 2609.08869 x2; 2510.12668 x2). So 166 records, 159 distinct other papers.
2. Stage 1: the 32 keyword hits, plus a manual pass over the other 134 records' contexts (table mentions, "ReDeEP achieves", baseline lists, numbers). Records with no context were checked by title and full text.
3. Stage 2: full text fetched for 122 records with an arXiv id, plus ACL Anthology (8) and Research Square (2) PDFs, and every file searched for "ReDeEP" (incl. "Re-DeEP", "RedeEP"). A paper is IDENTIFIED if it reports a ReDeEP number (copied or run) or re-implements ReDeEP or its ECS/PKS scores and reports a result with it. Papers that only describe, cite, or adapt a component without a result are excluded.
4. For each identified paper: (a) copies or re-runs, (b) whether it states which data the heads/layers (or ReDeEP's hyperparameters) were selected on and whether that is disjoint from the test set, (c) whether it reports the optimism (in-sample minus held-out).

## Final counts

- Citing records: 166 (159 distinct papers other than the author's two).
- Identified (report or re-implement ReDeEP): 22.
- Read in full text: 21. Full text unavailable: 1 (Spectral Head Screening, IEEE CCRIS 2026, closed; only the Semantic Scholar contexts were seen).
- Of the 21 read: 14 re-run or re-implement, 1 reports a number whose origin is not stated, 6 copy a published figure.
- State selection on data disjoint from the test set: 
  - for the heads and layers themselves: 1 (HeadAxis);
  - for ReDeEP's hyperparameters (counts of heads/layers, beta) on a validation split or a different dataset: 3 more (DarkLens, INTRYGUE, Dubanowska et al.), without saying that the ranking itself used that data (Dubanowska et al. do not say what the hyperparameters are);
  - FACTUM ranks every head and layer on training data only for its own scores; whether that applies to its ECS/PKS baseline is not explicit.
- Report the optimism (in-sample minus held-out for the same ranking): 0. Closest: Dubanowska et al. give both a same-dataset and an other-dataset number (RAGTruth: 0.7541 vs 0.7230 AUC, LLaMA-3 8B, Table 4) but present it as a generalisation failure and name only "hyperparameters".

## Table of identified papers

| # | Paper (year, id) | Copies / re-runs | Selection data stated? | Optimism reported? | Relevant sentence (verbatim from full text) |
|---|---|---|---|---|---|
| 1 | HeadAxis: Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs (2026, arXiv 2612.34434, ICLR 2027) | Re-runs (released chunk-level functions) | YES: ranks head and layer features, selects number of heads, layers and beta, on a group-disjoint validation split | No | "Using a fixed group-disjoint training/validation split with seed 0, we rank candidate head and layer features, fit min-max scales, and select the number of heads, number of layers, and beta in {0.1, 0.2, ..., 1.9} by validation AUROC." Also: "Dataset-specific fitting and model selection use only training data." |
| 2 | What LLMs Do in the Shadows (DarkLens), Kuleshova et al. (2026, 2610.23182) | Re-runs | Hyperparameters (top-k layers, top-n heads, beta) on a validation split; which data the head ranking used is not stated | No | "For ReDeEP, hyperaparameters are selected on the validation set by maximizing AUROC: we fix alpha = 1 fixed and search over top-k in {1,...,L}, top-n in {1,...,N}, and beta in {0.1,0.2,...,2.0}" and "The train/val/test split fractions were set to 0.4/0.4/0.2" |
| 3 | INTRYGUE, Kuleshova et al. (2026, 2603.21607) | Re-runs | "Hyperparameters" selected on a validation split (0.4/0.4/0.2); counts/heads not named | No | "hyperparameters for the ReDeEP method were selected using response-wise labels (instead of token-wise labels, as proposed in the original paper)... The train/val/test split fractions were set to 0.4/0.4/0.2" |
| 4 | Representation-based Broad Hallucination Detectors Fail to Generalize OOD, Dubanowska et al. (2025, 2509.19372) | Re-runs (token and chunk) | Hyperparameters tuned on one dataset (RAGTruth or Dolly), scored on the other; not stated to be heads/layers | Not named as optimism; Table 4 holds both numbers | "ReDeEP requires specific hyperparameter tuning to perform effectively on different datasets... it becomes glaringly apparent when evaluating on Dolly using hyperparameters optimized for RAGTruth, where the AUC is equivalent to that of a random classifier" |
| 5 | ToHA, Bazarova et al. (2025, 2504.10063) | Re-runs | Not stated | No | "For the RAGTruth dataset, the model settings were aligned with the original paper." |
| 6 | LUMINA, Yeh et al. (ICLR 2026, 2509.21875) | Re-runs (4 LLMs, RAGTruth, HalluRAG) | Not stated | No | Table 2: ReDeEP 0.7273 AUROC (Llama2-7B, RAGTruth). Text: existing methods "require selecting specific attention heads and transformer layers... the selection process is non-trivial and requires extensive hyperparameter tuning" |
| 7 | Rethinking Evaluation for LLM Hallucination Detection, Chen et al. (2026, 2605.11330) | Runs the official implementation | Not stated (default released settings) | No | "self-detect... (the default in the official implementation)"; "We focus on the chunk version"; Table 13: 7B 0.747 (450 resp.) / 0.737 (2,700); 13B 0.798 / 0.727 |
| 8 | BEATRICE (2026, 2609.37700) | Re-implements ReDeEP, -PKS, -ECS (answer-correctness task, not RAGTruth) | Not stated for ReDeEP | No | "We compare against 23 faithfully re-implemented detectors" |
| 9 | LUCID, KG-reasoning hallucinations (2026, 2606.19351) | Re-runs (token, chunk) | Not stated | No | "ReDeEP (chunk) (Sun et al., 2025) is a chunk-level method that divides retrieved context and responses into chunks" |
| 10 | EAEV (2026, 2609.08267) | Runs/reports as baseline | Not stated | No | "We run several strong baselines under the same evaluation protocol." (Qwen3-8B); main tables list ReDeEP rows |
| 11 | RETINA-SAFE / ECRT (2026, 2604.05348) | Runs as adapted baseline | Not stated for ReDeEP | No | "Table 5 compares ECRT with external baselines under the same seed13 grouped split and validation-tuned target-recall policy. We include... ReDeEP [14]" |
| 12 | D-SCAN, RAG poisoning (2026, 2608.06947) | Runs as baseline | Not stated | No | "We compare D-SCAN against... State-of-the-art detectors (HaloScope [5], ReDeep [22], and RevPRAG [23])" |
| 13 | FACTUM, Dassen et al. (2026, 2601.05866) | Re-implements ECS and PKS as the primary baseline (citation hallucination, NeuCLIR) | YES for its own scores: ranks every head and layer on the training set; stated that the feature pipeline is "applied identically to our FACTUM scores and the ReDeEP baselines" | No | "we rank all model components (i.e., each head at each layer) for each mechanistic score... using only the training set to prevent leakage"; "Our primary comparison is a re-implementation of the mechanistic scores from ReDeEP" |
| 14 | InterpDetect (2025, 2510.21538) | Re-implements ECS/PKS (TransformerLens); reports no ReDeEP number | n/a | No | "We extend the ReDeEP framework for computing external context scores (ECS) and parametric knowledge scores (PKS) with a fully open-sourced implementation" |
| 15 | RePCS (2025, 2506.15513) | Reports a ReDeEP number on its own benchmark; how obtained not stated | Not stated | No | "RePCS attains a ROC-AUC of 0.918, outstripping the strongest baseline (ReDeEP, 0.853)" |
| 16 | TPA (arXiv 2512.07515; same record as SPAD) | Copies published values (0.7458, 0.8244, 0.7285 equal Sun et al.) | n/a | No | "ReDeEP's Copying Heads were identified only on LLaMA-family backbones in the original release, with no head selection provided for Mistral." SPAD version: "we strictly adhere to their experimental setting" |
| 17 | RAGLens (ICLR 2026, 2512.08892) | Copies (values equal the published 0.7458 / 0.8244 etc.; source not stated in text) | n/a | No | Table row "ReDeEP 0.7458 0.6822 0.7190..." |
| 18 | Grounding Probes (2026, 2610.04642) | Copies | n/a | No | "The first three prior-work rows are as reported by Sun et al. (2025) on single-generator LLaMA outputs" (ReDeEP 0.824) |
| 19 | Temporal Multi-Signal Fusion, Itkin (2026, 2608.18115) | Copies (0.733; source not stated) | n/a | No | "ReDeEP (Sun et al., 2024) extracts proxy model activations and achieves 0.733 AUC on RAGTruth." |
| 20 | Symbolic grounding (2026, 2609.05025) | Copies from Dubanowska et al. | n/a | No | "ReDeEP results with the token-level method taken from Dubanowska et al. (2025)." |
| 21 | Internal Attention Divergence (2026, 2605.05025) | Copies from Bazarova et al. | n/a | No | "Baseline results are taken from Bazarova et al. (2025)." |
| 22 | Spectral Head Screening (IEEE CCRIS 2026, doi 10.1109/CCRIS71163.2026.11721879) | Copies per its Semantic Scholar contexts; FULL TEXT UNAVAILABLE | n/a | not seen | "their scores are taken from the official ReDeEP evaluation under matching generators, dataset, and chunk construction"; "We adopt the ReDeEP preprocessing protocol" |

## Read and excluded (examples that look relevant but are not identified)

- Behavioral Probes for Information Flow in LLM Swarms (2610.25966): adapts ECS/PKS with its own fixed late-layer selection; no ReDeEP result.
- LLM Microscope (2510.04013): uses PKS as a measure; no ReDeEP result.
- Turbulence Is Not What You Need (Research Square): "We do not run a heavier published system, such as... ReDeEP."
- Grounding or Lexical Overlap (GroundLM 2026): "ReDeEP... which we do not test."
- TraceDet (2510.01274): "ReDeEP is not applicable."
- Semantic Illusion (2512.15068): a "ReDeEP-style" attention baseline, not ReDeEP.
- Signed Layer-Level Evidence (Research Square): cites ReDeEP in a feature table only.
- All other records: citation or related-work mention only (checked: every file's ReDeEP mentions read, or reference-list-only).

## Full text not retrievable (closed access), contexts or titles only

Spectral Head Screening (no. 22, above, identified). Mention-only by their Semantic Scholar contexts, not verified in full text: Do LLMs Hallucinate Alike (MDPI, contexts show it only contrasts CPU cost with ReDeEP), RAG hallucination mitigation survey (Springer), systematic review (IEEE AiDAS), LightweightRAG, Empirical Analysis ... Semantic Fidelity (IEEE ICASST; proposes ReDeEP comparison as future work), KEIR @ CIKM, VERIFYRAG, ISFJ-RAG, Methodology for Evaluating the Occurrence... Errors (IEEE), others with one passing context. No context at all and not read, so undetermined: TrackLGD (Inf. Sci.), HaluGNN (ESWA), and six marketing/medical/fire-detection papers (Elsevier, IEEE, Springer) with titles unrelated to ReDeEP.

## The three papers the appendix describes

**kuleshova2026darklens (2610.23182).** Description is accurate: counts (top-k, top-n) and beta are searched on a validation split (0.4/0.4/0.2), the paper does not say which data the head ranking used, and optimism is not reported. I did not re-check the claim about the released code. The footnote's "counts and weights" applies to DarkLens literally; INTRYGUE says only "hyperparameters". It is no longer "the closest": HeadAxis (item 1) states that it ranks head and layer features on a group-disjoint split.

**chen2026rethinking (2605.11330).** Accurate. Table 13 gives 0.747 (7B, 450 own responses) and 0.737 (all 2,700); 13B 0.798 and 0.727. They name the chunk version and call self-detect the default of the official implementation (footnote to the Jeryi-Sun repository). They do not literally write "we ran the official code" for the numbers. They cite ReDeEP as "Zhang et al., 2024" (wrong authors), and their F1 threshold is set on the test set (A.2, "may yield optimistic F1 values"), which is about thresholds, not head selection.

**dassen2026factum (2601.05866).** "Ranks its own components on training data only" is accurate. "A different detector, not a run of ReDeEP" is accurate for the detector, but FACTUM's primary baseline is "a re-implementation of the mechanistic scores from ReDeEP" (ECS, PKS), put through the same train-only feature selection, on a different task (citation hallucination, NeuCLIR). It is therefore one of the papers that re-implement ReDeEP's scores.

## Does the sentence in the appendix hold?

"None of the 12 states that it re-ranks the heads and layers on data disjoint from the test set and reports the optimism": the conjunction still holds, because none of the 21 read reports the optimism. The first half does not hold alone: HeadAxis states held-out ranking of heads and layers, and three others state held-out selection of ReDeEP's hyperparameters. Suggested wording: "One (HeadAxis) states that it ranks heads and layers on a split disjoint from the test set, three more tune ReDeEP's hyperparameters on a validation split or another dataset; none reports the optimism." The counts 160 / 13 / 12 are also not reproduced: today's screen gives 166 / 22 / 21 (1 unavailable).

Caveats: HeadAxis (2612.34434) and some others may postdate 15 Dec, which would explain part of the difference in counts; dates were not retrieved (rate limit). Table values in `tab:redeep_runs` other than the ones checked above (Chen, LUMINA 0.7273, ToHA 0.68, Dubanowska per-task 0.395/0.636/0.577) were not re-verified.
