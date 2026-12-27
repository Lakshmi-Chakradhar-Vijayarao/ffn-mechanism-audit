# Gate SB (DRAFT): does the pooled-vs-within-task pattern hold on a second benchmark? (27 Dec 2026)

Status: DRAFT, not frozen. Nothing has been run. Numbers marked "guess" or "unverified" are listed in section 8.

Reason: the strict review (STRICT_REVIEW_27Dec.md, section c "Single benchmark" and fix 1) says the compression of pooled AUROC could be a property of RAGTruth's task mix, not of detectors. Gate G (25 Dec) already covers other generators on RAGTruth. This gate covers another dataset.

## 1. Hypothesis and estimand

H1: on a second RAG benchmark with a task or domain label, pooled AUROC of a text-only detector exceeds its within-group AUROC, because most response pairs are between groups and group metadata alone ranks those pairs well.

Definitions, same as the paper:
- Group g = the benchmark's task or domain label (RAGBench: the subset).
- Pooled AUROC = AUROC over all responses.
- Within AUROC = AUROC over pairs in the same group, computed as the pair-weighted pool over groups (the paper's "within-task pairs" value). A macro average over groups is reported as a second view.
- Between share = fraction of clean-hallucinated pairs that lie in different groups.
- Metadata model = logistic regression on group one-hot + log1p(word count of the response) + number of source documents (the analogue of chunk count), out-of-fold, 20 seeds x 5 stratified folds (group x label), predictions averaged over seeds.
- Primary estimand, per detector d in {LettuceDetect, HHEM-2.1}: Delta_d = pooled AUROC minus within AUROC.
- Secondary estimand: the metadata model's AUROC on between-group pairs (call it M_between) and the between share.
- Tertiary estimand: refit increment of d over metadata (cross-fitted logistic, as in the paper's Table 1 and Gate RM).

Why not "spread across six detectors": only two detectors can be scored cheaply (section 3). A spread of two numbers is not interpretable. The claim tested here is the mechanism (pooled exceeds within because between-group pairs are easy for metadata), not the six-detector spread. The paper must say so.

## 2. Why existing data cannot answer it

- The six-detector scores exist only for RAGTruth's 450 Llama-2-7B test responses.
- The LettuceDetect and HHEM scores for all 2,700 RAGTruth test responses (all generators) are still RAGTruth, with the same three task types, so Gate G is the limit of what they can show.
- No scores exist for any other dataset. The paper's limitation paragraph says other datasets (Dolly) would show whether the pattern holds.

## 3. Candidate benchmarks

Verified by fetching the Hugging Face dataset page on 27 Dec 2026:

**RAGBench (galileo-ai/ragbench), recommended.**
- 12 subsets: covidqa, cuad, delucionqa, emanual, expertqa, finqa, hagrid, hotpotqa, msmarco, pubmedqa, tatqa, techqa. Parquet, cc-by-4.0.
- Row per response with question, documents, generated response, boolean `adherence_score` (response supported by the documents), sentence-level support fields. Hallucinated = adherence_score False.
- Generator gpt-3.5-turbo-1106; labels from gpt-4o annotation (per the page).
- Group label = subset. This is a domain/dataset label, not a task type like RAGTruth's QA / summary / data-to-text. The paper must call it "subset", not "task", and say the groups are not the same kind of label.
- Page lists train 1.25k / validation 267 / test 246 rows for the view shown; per-subset test counts and positive rates are NOT verified.

Mentioned in search results but not checked at the source:
- FaithBench (summarization only, one task, so no between-task pairs; useless for this estimand).
- LLM-AggreFact (a collection of 11 datasets including RAGTruth; the datasets could serve as groups, but its labels and licences were not checked).
- "Dolly-based" RAG hallucination subsets: a search found nothing. Unverified that such a labelled benchmark exists. Not recommended.

Detectors scorable here from public models, no 13B scorer, no private ReDeEP helper, no white-box access:
- LettuceDetect base (KRLabsOrg/lettucedect-base-modernbert-en-v1): trained on RAGTruth only (per its paper), so RAGBench is out of its training data. Already run by our script 21_rescore_finetuned.py.
- HHEM-2.1-open (vectara/hallucination_evaluation_model): about 0.1B parameters, Apache-2.0, no stated context limit. Its training data is not stated on the model card, so contamination with RAGBench is unverified.
- Not scorable cheaply: ReDeEP, LUMINA, TPA, RAGLens. They read a generating model's internals; RAGBench responses come from gpt-3.5-turbo, which we cannot open. Scoring them would need a proxy model reading gpt-3.5 text, a different instrument. Out of scope; the paper keeps "two of six detectors" for this check.
- Optional third detector (a small text-only checker such as MiniCheck): not verified here; add only if the author wants a three-point spread. Check training-data overlap with RAGBench first. Any model trained on RAGBench (some commercial small judges are) must be excluded or flagged.

## 4. Data and protocol (to freeze)

- Split: RAGBench test split, all 12 subsets, scored as released. If a subset has fewer than 10 hallucinated or 10 supported responses it is reported but not counted (same rule as Gate G).
- Input form: context = the concatenated documents in dataset order, answer = the response, question prepended as in the RAGTruth runs. If the context exceeds a model's limit, truncate from the tail and record the count truncated. Report results with and without truncated rows.
- Scoring: LettuceDetect = max token hallucination probability; HHEM = 1 minus consistency (identical to the RAGTruth run).
- Bootstrap over responses, 2,000 resamples, seed 12345, stratified by group x label; models fixed.

Instrument checks (STOP if either fails):
- I1: re-score 30 fixed RAGTruth responses on the Kaggle GPU. Scores must match the saved ragtruth_finetuned_scores.json within 0.01 for both detectors (numerical drift between MPS and CUDA expected to be small). If larger, state it and compare only AUROC ranks (Spearman >= 0.99).
- I2: label sanity. Report hallucination rate per subset; if any counted subset has a rate above 0.6 or below 0.03, report it and exclude it from the macro average.

## 5. Make / kill rule (fixed in advance)

Let Delta_d have a 95% bootstrap interval [lo_d, hi_d].

- CONFIRMED: lo_d > 0 for both detectors AND M_between >= 0.70 AND between share >= 0.50.
- NOT CONFIRMED (RAGTruth-specific): hi_d <= 0.02 for both detectors, or the between share is below 0.30 (the design has no room to compress).
- MIXED: anything else (one detector, or M_between below 0.70).

What each outcome changes in the paper:
- CONFIRMED: one sentence in the abstract and Section 4 ("also on RAGBench, 12 subsets") with both Delta values; the single-benchmark limitation becomes "two benchmarks for the two text-only detectors; the four model-reading detectors only on RAGTruth". Title stays. Add an appendix table.
- NOT CONFIRMED: the abstract and title scope to RAGTruth's task mix ("on RAGTruth"); Discussion says the compression is a property of this benchmark's design; the paper's contribution is restated as a protocol, not a general finding about detectors. The limitation moves to the front of Section 4.
- MIXED: report both detectors and M_between in the body next to Table 1, name the failing condition, and keep the title with "on RAGTruth" added to the abstract's first sentence. No general claim.

Not changed by any outcome: Table 1, the increments on RAGTruth, the ReDeEP case study.

Interpretation caveat, to be written into the paper whatever the outcome: RAGBench labels come from a language-model annotator and its subsets differ in more than task. A non-confirmation could come from label noise, and a confirmation could come from subset base-rate differences. The between-subset base rates are reported so a reader can see this.

## 6. Sample size and power note

- Size is not ours to choose beyond the test split. Expected 1,500 to 2,500 responses over about 10 counted subsets, but the real count is unverified (step 0 below reads it before any scoring).
- Rough power (guess, Hanley-McNeil approximation): a subset with 22 hallucinated and 128 supported responses has a standard error of about 0.06 on a within-subset AUROC near 0.75. Averaged over 10 subsets the macro within value has a standard error of about 0.02. The pooled-minus-within difference is paired, so its interval should be tighter than that; the paper's RAGTruth interval for the same quantity is the reference once Gate G's numbers are read.
- If positives are rarer than 10% per subset, the macro view loses power first; the pair-weighted view is less affected. The rule in section 5 uses the pair-weighted view for this reason.
- Smallest effect the rule can call: about 0.04 in Delta. Smaller effects will fall in MIXED. State this in the paper.

Step 0 (no GPU, cheap, before freeze): read per-subset test counts and positive rates from the dataset files and compute the between share and M_between on metadata alone. This tells us before any GPU time whether the design has room to compress. If the between share is below 0.30 here, the answer is already NOT CONFIRMED by rule and no scoring is needed.

## 7. Runtime estimate (Kaggle T4 or P100)

Measured, on the author's local machine (Apple M2, MPS or CPU), from decision-point/h1/results/log_21_rescore.txt, RAGTruth prompts:
- LettuceDetect: about 2.0 s per response (5,376 s at response 2,400).
- HHEM-2.1: about 2.8 s per response (7,561 s at response 2,664).

No measured Kaggle T4/P100 speed exists for these two detectors. Estimates below are guesses.

| Stage | Estimate | Basis |
|---|---|---|
| Step 0 metadata and counts (CPU, local) | under 5 min | guess |
| Download models + dataset on Kaggle | 5 to 10 min | guess |
| I1 check, 30 RAGTruth responses | 1 to 2 min | guess |
| LettuceDetect on 2,000 responses | 10 to 25 min | guess: 5 to 10 times the local M2 speed, if RAGBench contexts are no longer than RAGTruth prompts |
| HHEM-2.1 on 2,000 responses | 15 to 30 min | same guess |
| Analysis (CPU, bootstrap) | 10 to 20 min | guess |

Total about 1 to 1.5 hours of GPU wall time in one kernel, one account. If RAGBench contexts are much longer (finqa, tatqa, cuad hold long documents) the scoring stages could be two to three times longer; still well under 12 hours. The estimate will be updated after the first 100 responses are timed in the kernel.

## 8. Not verified (read before freezing)

- Per-subset RAGBench test counts and hallucination rates.
- Whether HHEM-2.1-open's training data includes RAGBench.
- That LettuceDetect has no RAGBench exposure: taken from its paper and PyPI page (RAGTruth only); not confirmed from the model card.
- Whether RAGBench's subsets are a fair stand-in for "task type".
- Existence of a Dolly-based labelled RAG benchmark (search found none).
- Licences and label details of LLM-AggreFact datasets and FaithBench.
- All Kaggle runtimes (guesses).

## 9. Is the compute worth it?

Yes, narrowly. Every outcome in section 5 changes a sentence the paper cannot leave as it is: the scope of the title and abstract, and the limitation. The strict review ranks this first among the changes that need new work. It is cheap (about 1 to 1.5 GPU hours, two released models, no private code). Its weakness is that it covers two of six detectors and a benchmark with model-written labels, so a positive result narrows the limitation but does not remove it. If the author expects to cite only RAGTruth anyway, this check is not worth it. Step 0 is worth doing regardless, as it needs no GPU.

## 10. Next action and what the author must supply

1. Author reads this draft and either says freeze, edits, or drops it.
2. On a freeze: run Step 0 locally (CPU). If the rule is not already decided by it, continue.
3. Author supplies a Kaggle token for one account (one kernel; no parallel limit issue). Scripts will be dry-tested on fake data and on 30 real RAGTruth rows locally first.
4. After results: write the paper change in section 5 for the author to review; no change is made to the posted version without the author's yes.

STATUS: FROZEN 2026-12-27 13:18:23 IST on the author's yes ("go ahead and complete everything from here"). Text below is the draft unchanged.
