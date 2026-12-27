# Gate G: does the pooled-vs-within pattern hold on RAGTruth's other generators?

Written 25 Dec 2026, before any run. Reason: an independent review judged one generator the main scope objection. Two of the six detectors (LettuceDetect, HHEM-2.1) are text-only and already have scores for all 2,700 RAGTruth test responses (decision-point/h1/results/ragtruth_finetuned_scores.json, scored 11 Nov 2026), so the decomposition can be computed on the five other generators with no new model run. The four detectors that read the generating model cannot be scored here without new GPU runs; this gate does not claim anything about them.

## Data
- Per generator g in {gpt-3.5-turbo-0613, gpt-4-0613, llama-2-13b-chat, llama-2-70b-chat, mistral-7B-instruct} (plus llama-2-7b-chat as the reproduction check): its 450 test responses, label = any span label (response.jsonl), task from source_info.jsonl.
- Metadata score: logistic regression on task one-hot + log1p(whitespace word count), out-of-fold over 20 seeds × 5 stratified folds, averaged over seeds (same construction as the paper's pooled metadata, without chunk count, which exists only for ReDeEP's 7B release).
- Pair AUROCs (pooled, within-task pairs, between-task pairs) as in the paper; bootstrap over responses, 2,000 resamples, seed 12345, models fixed.

## Instrument check (STOP if it fails)
On llama-2-7b-chat, LettuceDetect and HHEM pooled and within-task values must equal the paper's (0.832/0.792 and 0.796/0.708) within 0.001.

## Readouts per generator
For LettuceDetect, HHEM and metadata: pooled, within, between with intervals; for each detector the paired difference pooled − within; the between-task share of pairs; hallucination rate per task.

## Decision rule (fixed now)
- Primary: H1 = for a given generator and detector, pooled − within has an interval above 0.
- If H1 holds for both detectors on at least 4 of the 5 other generators: §3 and the Discussion add one sentence that, for the two text-only detectors, pooled exceeds within-task AUROC on those generators too (with the range), and the limitations paragraph keeps "one generator" for the four model-reading detectors only.
- Otherwise: report which generators fail, in the appendix and in the limitations paragraph, and change nothing else.
- A generator whose smallest task has fewer than 10 clean or 10 hallucinated responses is reported but not counted (its within-task value is too unstable); the count of 4 of 5 then becomes "all but one of the counted generators".
- Nothing about the four model-reading detectors, and no existing result, is changed.
