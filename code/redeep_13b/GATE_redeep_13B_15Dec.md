# Experiment gate: ReDeEP chunk scores on Llama-2-13B (frozen 15 Dec 2026, before any GPU run)

Scope: one model (Llama-2-13B-chat), one dataset (RAGTruth test, 450 responses), one detector (ReDeEP chunk-level). Nothing else is run under this gate: no Llama-3-8B, no token-level ReDeEP, no new within-task or random-component analyses.

## Hypothesis
On Llama-2-13B, as on Llama-2-7B, ReDeEP's held-out response-level score is indistinguishable from a metadata model that needs no model access (task + log response words + number of chunks). On 13B that metadata already reaches 0.832 pooled [0.792, 0.871] (redeep_task_baselines_all_models.json), and the published ReDeEP chunk score is 0.8244.

## Why existing data cannot answer it
ReDeEP released per-chunk scores only for Llama-2-7B. The 13B folder holds only topk_heads.json and hyperparameter files. Without per-chunk 13B scores, neither held-out AUROC nor the paired comparison with metadata can be computed.

## What is run, and what it is called
ReDeEP's chunk_level_detect.py keeps every attention map and all 32 knowledge-layer logit tensors in memory: about 26 GB of weights plus roughly 30 GB of attentions at 3,000 tokens. That does not fit Kaggle's 2×T4 (2 × 15 GB). We therefore **re-implement the scoring with forward hooks**. The hooks keep only the response-row attention of the 32 released candidate heads and compute the logit-lens JSD per response chunk, then discard it. Quantisation is not used.

Preserved from their code:
- the copy-head list `topk_heads.json[:32]`;
- layer-major head order in the score dict;
- knowledge layers 0–31 (7B) and 8–39 (13B), keyed `layer_0..31` by position;
- the norm quirk (`i == num_hidden_layers-1` uses the enumerate index, so 13B layer 39 gets a second norm and 7B layer 31 does not);
- `prompt[:12000]`;
- the 7B tokenizer for the chat template;
- the `-4` prompt-span offset;
- BGE-base-en-v1.5 similarity;
- fp16 weights.

The result is reported as "re-implemented scoring, validated against the released 7B scores", never as "re-ran their code".

## Step 0: instrument check on Llama-2-7B (must pass before any 13B GPU time)
Run the exact kernel code on Llama-2-7B-chat and compare it with the released `llama2_7B_response_chunk.json` (450 responses).

| Check | Pass rule |
|---|---|
| I0a spans | `r_span` identical for ≥ 99% of chunks |
| I0b knowledge-layer scores | Spearman ≥ 0.99 for each of the 32 layers across chunks |
| I0c head scores | for ≥ 95% of chunk × head cells, abs difference < 1e-3 (the argmax over prompt spans may flip on near-ties) |
| I0d end-to-end | in-sample response AUROC with released settings (3, 4, 0.6, 1), computed by audit.py on our scores, within ±0.005 of 0.7473 |

If any check fails, stop: no 13B run, no paper change. The failure is logged in CHANGELOG as a non-equivalent re-implementation.

## Step 0b: 13B pilot
Run the 10 longest 13B test responses. Pass rule: no out-of-memory error, and measured throughput extrapolates to under 10 h per Kaggle session (otherwise shard). Pilot outputs are not analysed.

## Step 1: 13B reproduction
Released 13B settings: (i, j, k, m) = (9, 3, 1.8, 1), candidate heads `topk_heads.json[:32]`, layers 8–39.
- **R-pass:** in-sample response-level AUROC within ±0.02 of the published 0.8244.
- **R-fail:** reported as "our scoring gives X against the published 0.824". Step 2 is still run, but every 13B number is described as about our scores, not about ReDeEP's published run.

## Step 2: decision (same procedure as gate P, paired_ci.py parameterised for 13B)
Five-fold stratified response folds, 20 seeds, ranking and scaling refit on training folds (audit.py `heldout`), paired bootstrap inside each test fold (2,000 draws).

| Outcome | Rule (95% paired CI) | Paper text |
|---|---|---|
| H1 indistinguishable | CI of held-out ReDeEP − metadata contains 0 | "The 7B finding replicates on 13B: held-out ReDeEP X vs metadata Y, difference d [CI]." Abstract sentence on 13B moves from "labels-only baseline matches the published value" to the held-out comparison. |
| H2 ReDeEP better | lower bound > 0 | "On 13B the held-out detector beats metadata by d [CI]." Abstract's generality is limited to 7B; the 13B labels-only sentence stays, explicitly as not an audit of ReDeEP. |
| H3 ReDeEP worse | upper bound < 0 | Reported as such; same abstract change as H1 plus the direction. |

Also reported, with no decision attached:
- increment (metadata + ReDeEP − metadata) with paired CI;
- in-sample minus held-out optimism.

## After either outcome
- Add a 13B row to tab:decomp and rewrite the one abstract sentence using the text above.
- Push scripts and results to ffn-mechanism-audit only after a separate yes.
- Sun hears nothing until he replies to the 15 Dec email.
- No further GPU runs are opened from this result.

## Run hygiene
- JSONL is appended per response, so a timeout keeps completed work; it is resumable by response id.
- Pilot runs before the full run.
- The kernel file is byte-identical to the one dry-tested on CPU.
- transformers, torch and sentence-transformers versions are logged.
