# Uninterpretable Nulls in Interpretability Intervention Studies: A Closed-Book Case Study and a Validity Checklist

**Lakshmi Chakradhar Vijayarao**
Independent Researcher
`lakshmichakradhar.v@gmail.com`

## Abstract

Interpretability intervention studies routinely report a null -- a patch
changed nothing, or nothing differentially between two components -- as
evidence about a mechanism. We show such a null can be uninterpretable for
cheap-to-check, rarely-checked reasons, and supply the checks: a testbed
*competence ceiling*, *degeneracy contamination* of the outcome metric, and an
exact power calculation for held-out *direction validity*, assembled into an
eleven-item validity checklist -- eight for causal-patching studies, two for
passive probing, one for automated labels.

Our case study asks whether three small models show a closed-book
FFN-vs-Attention hallucination asymmetry analogous to the retrieval-augmented
one ReDeEP reports. All three checks fire: the base model is correct on only
3.3% of items, over half of nominally hallucinated completions are degenerate
repetition loops rather than confabulations, and the causal-patching direction
never clears a held-out validity gate (evaluated on a closely, but not
exactly, matching direction estimate; a direct check of the direction actually
patched shows the same pattern once multiple-comparison correction is
applied). Together they leave the target hypothesis untestable on this
testbed, and we report the resulting causal and passive nulls as
uninterpretable *under a stated bridge assumption* (A2, §4.3) that we name
explicitly and test at three points here (§6) with mixed, and on balance
unfavorable, results: a coarse oracle-direction ceiling check finds one
supporting data point (a maximally in-sample direction moves the flip rate
several times above the floor the paper's actually-tested directions leave it
at), a 30-direction dose-response test at L8 FFN -- varying held-out AUROC
directly and measuring the realized flip rate at each point -- finds no
significant correlation (rho=-0.124, bootstrap 95% CI [-0.47,0.28]), and the
identical sweep at L9 FFN finds a *significant* correlation running *opposite*
to what A2 predicts (rho=-0.659, p=7.4x10^-5, CI [-0.83,-0.37]):
better-separated directions produce fewer flips at that cell. On a design this
narrow (two cells, one label, one architecture) we do not read the L9 result
as evidence of a real inverse mechanism, but it closes off the hope that a
wider sweep would eventually turn up A2's predicted positive relationship --
it has not, at either cell tested -- and leaves the assumption's direct
evidence leaning mildly against it rather than neutral, not evidence the two
components are equally causal.

We also apply items 1--3 to two external published studies with released code,
to check whether the checklist targets a recurring failure mode rather than an
artifact of this testbed: all three checks pass cleanly for Inference-Time
Intervention, while the released code that reproduces ReDeEP's headline AUROC
for one tested condition selects its heads and layers on the same in-sample
chunks used to report that AUROC, with no held-out split present in the
executed path -- which does not establish that no validation set was used
elsewhere in their pipeline, only that this specific artifact does not
demonstrate one.

Run instead on Qwen2.5-1.5B-Instruct, a larger, instruction-tuned model where
the competence ceiling (25.7%-33.0%) and degeneracy rate (0.0%) both clear
substantially, the identical causal-patching and degeneracy-check protocol --
now also checked against this paper's own exact direction- validity gate
(decisive once the positive-class cap is lifted the same way this paper lifts
GPT-2's negative-class cap, p 10^-7, though the small kernel-holdout alone
does not clear it) and a six-point dose-response sweep (c=10-60: null through
c=20, a judge-label onset at c=30, both labels significant and growing from
c=40 on) -- finds a component-specific causal effect that survives
Holm-Bonferroni correction against both a random-direction control and the
opposite component (McNemar p=4.9x10^-5 to p=1.9x10^-7 at n=300, holding and
growing more significant on a full-pool rerun at n=575 with no item overlap
between the two, p=5.7x10^-8 to p=2.0x10^-13), and that a direct contamination
check confirms is not degenerate-loop artifact (0% degeneracy in every
condition, flipped or not). An independent second judge model's rescoring of a
subsample was attempted but proved uninformative -- the only non-gated small
model available is itself miscalibrated on this task -- and the
fold-seed/estimand checks §4.5-§4.7 require on the passive side, and a
second-architecture replication, remain open. We report this as a real effect
surviving more of this paper's own checklist than any other causal cell in the
paper, not a general confirmation: the two findings sit on testbeds that clear
a different number of this paper's own checks, which is exactly the
distinction this paper argues should govern how a null or a finding is read.

We do not claim FFN over-retrieval is present or absent in closed-book
generation, only that this testbed and instrument cannot decide the question,
and we give the checks a claim either way would need to pass.

## 1. Introduction

A large fraction of mechanistic-interpretability claims rest on an
intervention: patch an estimated direction or activation into a model, measure
whether the model's output changes in a specified way, and read the result as
evidence about a mechanism. When such an experiment returns a null -- the
intervention changed nothing, or changed nothing differentially between two
components -- that null is usually reported as evidence about the mechanism.
This paper is about two ways that reading can be wrong, both of which we hit
directly, and neither of which is routinely checked.

The first is a **competence ceiling**. A flip-to-correct metric can only move
if the model is capable of producing the correct answer at all; if the base
model is near-zero-accuracy on the testbed, the metric is floored by
construction and every downstream comparison inherits that floor. The second
is an **outcome-metric contamination**. "The generation changed from wrong to
right" measures semantic correction only if the baseline generations are wrong
*answers*; if a large share are degenerate repetition loops, an intervention
that "fixes" them may only have broken the loop -- a generic perturbation
effect, not a targeted semantic one. Both failure modes are cheap to detect,
expensive to ignore, and invisible in the summary statistics such papers
usually report. We found them while trying to answer a specific mechanistic
question, and that question is now the least reliable thing in this paper; the
diagnostics are the most reliable.

**The question we set out to answer.** ReDeEP (Sun et al., ICLR 2025)
localized one mechanism by which fluency and factuality diverge in
retrieval-augmented generation: FFN sublayers -- each transformer block's
position-wise feed-forward (MLP) module, as distinct from its Attention
sublayer -- overriding retrieved context, a "Knowledge FFN" over-retrieval
pattern. We asked whether an *analogous* asymmetry -- FFN sublayer activity
relating more strongly to hallucination than Attention sublayer activity -- is
detectable in pure closed-book generation, where there is no retrieved context
to override. This is not a direct test of ReDeEP's mechanism, which is defined
over response tokens with retrieved context present, whereas every passive
probe here reads the model's forward pass over the *prompt only*, before
generation (§3). These are different questions, and we describe our results
only in terms of the one we actually ran.

**What we found instead.** The intended test is not answerable on this
testbed, for three separable reasons -- each a check any comparable study
could run cheaply. The outcome variable barely exists: only 27/817 (3.3%)
items are correct under an independent LLM judge, and the 283
previously-unused items add exactly zero (§4.1). Over half the completions in
each of our three pools are repetition loops rather than confabulations,
near-balanced across label classes, so degeneracy is confounded with the
outcome in both arms of a flip-rate comparison (§4.2). And a
direction-validity gate finds no held-out signal for a closely related
direction estimate (cosine 0.74-0.80 with the direction the causal test
actually patches, §4.3) at the 3:8 held-out split the gate kernel used -- a
per-class cap, not a data limit, set that size, with the 27 judge-correct
items binding; a direct held-out check of the patched direction itself shows
the same pattern once multiple-comparison correction is applied (§4.3).

Given all three, the causal null we do observe is not evidence that the two
components are equally causal. No FFN-vs-Attention difference survives
correction at any tested configuration, under two labels, at two injection
sites, at n=467 and n=750; the single nominal exception, a common-site
p=0.049, does not survive Holm correction across even its own four tests. It
is what an uninformative instrument returns.

**Contributions.**

-  **A competence-ceiling diagnostic** (§4.1), obtained by judging every item
   in the benchmark split rather than only the subset an earlier heuristic
   could score. It shows the testbed, not the sample size, is the binding
   constraint, converting "we need more data" into "more data of this kind
   cannot help."

-  **A degeneracy pre-filter for flip-rate metrics** (§4.2): one
   deterministic, model-agnostic check -- a 4-, 5-, 6- or 8-word phrase
   repeated 3+ times -- reported with its rate on three pools, its balance
   across label classes, and its effect on both the causal test and the
   passive probe.

-  **A direction-validity gate with an exact minimum-detectable-effect table**
   (§4.3, §5), replacing "n is small" with the exact null distribution of a
   held-out AUROC over all binomn_++n_-n_+ label arrangements, tabulated as a
   function of both class counts.

-  **An eleven-item validity checklist** (§5) -- eight for causal-patching
   studies, two for passive probing, and one for any study resting on an
   automated label -- distilled from the above plus the controls this paper's
   own causal section required, with a table stating when it binds and when it
   does not. It is the component we intend to be exportable, written to be
   read independently of anything about FFNs.

-  **An external test of that checklist on two published studies** (§5.2),
   using only their released code and artifacts. Items 1--3 do *not* fire for
   Inference-Time Intervention: its baseline accuracy is far from a floor, its
   released generations show a degeneracy rate an order of magnitude below
   ours, and its held-out head-selection check is 57x larger in total than
   this paper's gate (93-101x in positives, 42-43x in negatives) and, once
   quantified, more than adequately powered. Item 3 *does* fire for ReDeEP:
   the released code that reproduces its headline chunk-level AUROC for the
   one tested condition selects which heads and layers to trust by scoring
   them against the label on the same in-sample chunks that AUROC is then
   computed on, with no held-out split present in the executed path. Three
   verdicts across two studies and three items -- silent, silent, firing --
   rather than a uniform result in either direction.

-  **A fold-seed sensitivity result for passive probes** (§4.5), including an
   exact decomposition of an AUROC discrepancy this repository itself
   contained, and evidence that the argmax "peak layer" is not a
   well-identified quantity at this sample size.

-  **A worked case study in interpreting a grouped-CV "collapse"** (§4.7), in
   which two permutation controls, a pair-type decomposition and a
   group-variable-only ceiling calculation tell against both the leakage
   reading and the estimator-artifact reading, and leave a narrower claim:
   standard K-fold CV overstates unseen-topic performance by 0.13-0.17 AUROC,
   by a mechanism these experiments cannot identify.

We deliberately do not claim a mechanistic finding. The peak-versus-peak
margins this literature compares are 0.003-0.011 AUROC on our data. That is
between one-fifth and one times the 0.013-0.022 SD that changing only the
cross-validation fold seed produces on the same features over 50 seeds (full
range over those 50 seeds: 0.055-0.100; 0.037 between the two seeds this
repository happened to use, §4.5). And the causal instrument does not clear
its own validity gate. What we can support is the negative methodological
claim, and the checks that would need to pass before a positive one could be
made.

## 2. Related Work

**Parametric factual knowledge in FFN sublayers.** ROME (Meng et al. 2022) and
MEMIT (Meng et al. 2023) causally locate and edit specific facts by writing to
mid-layer FFN weight matrices; Knowledge Neurons (Dai et al. 2022)
independently identifies FFN-resident neurons whose activation correlates with
specific factual recall. Our claims are far weaker and of a different type: we
do not establish an FFN-resident mechanism, and we do not claim to have
refuted one. We report that a particular closed-book instrument cannot decide
the question.

**RAG-scoped FFN over-retrieval.** ReDeEP (Sun et al., ICLR 2025) reported FFN
override of retrieved context during RAG hallucination. Follow-up work (Huang
et al. 2025; Wang 2025; Dassen et al. 2026; Xiong et al. 2025) refines this
mechanism or extends it with sparse-autoencoder tooling, but all remain
RAG-scoped. Our setting is closed-book and prompt-only (§3), so it is at best
an analogue of theirs, not a replication attempt, and a null here says nothing
about the RAG result.

**Detection without correction.** An independent finding (Roy et al. 2026)
reports that output-confidence baselines beat activation probes above 410M
parameters, and that residual-stream steering flips 0/7 tested models'
generated answers toward correct across 42 configurations on GPT-2-scale
models. Our causal section reaches a compatible null at the component level,
but we are explicit that our version of that null is uninterpretable for the
reasons in §4.1-§4.3 rather than being an independent confirmation.

**Black-box detection.** Semantic entropy (Kuhn et al. 2023) and SelfCheckGPT
(Manakul et al. 2023) operate purely on output text and generalize to closed
API-only models where hidden states are unavailable -- the actual
production-relevant baseline mechanistic probes would need to beat. We make no
such comparison here and flag its absence explicitly.

**Sparsity and steering method provenance.** The 100/768-dimension sparse
probe result (Appendix C) is consistent with Kantamneni et al. (2025), which
finds dense L1 probes often match or beat trained SAE probes; it is not
evidence for a claim made by the superficially similar O'Neill et al. (2025),
which does not make this comparison. The difference-of-means steering method
used throughout descends from Inference-Time Intervention (Li et al. 2023).

**Validity checklists and audits.** The closest relatives of this paper's
contribution are not mechanism papers but protocol audits. Hewitt and Liang
(2019) set the template for probing: a probe's accuracy is uninterpretable on
its own, and what licenses a claim is its *selectivity* against a control task
the same probe is fit on. Two recent audits make the analogous point for
hallucination detection. Janiak et al. (2025) show that reported detection
AUROCs depend heavily on the correctness label used -- swapping a
lexical-overlap metric (ROUGE) for an LLM judge drops several established
methods by up to 45.9% -- the same substitution §6 makes, on the same kind of
label (kappa=0.04); on our data the swap moves the probe's AUROC *up* rather
than down (§4.6), which we read as the two labels being noisy about different
things rather than as a disagreement about the audit's point. Hussain and
Kantarcioglu (2026) show that four of six widely-used hallucination-detection
corpora embed the reference answer in the model's input, so a text-similarity
baseline with no access to model internals scores near-perfectly, and that
only three of the many previously reported high-AUROC cells survive their
verification checks. Our checklist is scoped complementarily to both: it
targets intervention experiments rather than the passive detection benchmarks
those audits cover. The closest genre-match for the intervention side
specifically is the activation-patching methodology literature discussed next.

**Activation-patching methodology and validity.** Three recent works are more
directly on-topic for this paper's causal-patching checklist items than the
passive-detection audits above; we engage them explicitly rather than claim
novelty where none exists. Zhang and Nanda (2024, ICLR) show that activation
patching's evaluation metric and corruption method both materially change a
patching experiment's headline effect size and recommend standardized metrics
and sensitivity reporting -- overlapping with item 5 (injection-site
confounds) and item 7 (report a null at the resolution the claim needs) as
general cautions, but without an exact enumerable test for either. Heimersheim
and Nanda (2024) give practical guidance on choosing a clean/corrupted-run
pair and warn against reading a raw effect size without an informative control
-- anticipating item 4 (is the control genuinely from a different source) and
item 6 (is a null distinguishable from a random-direction baseline, at the
observed floor) as qualitative guidance rather than item 3's exact
MDE/false-accept calculation. Makelov, Lange, Geiger and Nanda (2024, ICLR)
show a subspace-patching intervention can appear to move a represented feature
through a causally disconnected "dormant parallel pathway" -- an illusion of
genuine control that is precisely the failure mode item 4 exists to catch;
their result argues *for* item 4's necessity, not a substitute for its
checkable procedure. Item 8 (does an alternative estimation method change the
conclusion) is standard sensitivity-analysis practice none of the three states
as a numbered requirement, but none would dispute either.

We read all three as already establishing, for causal-patching specifically,
that conclusions are sensitive to metric, corruption method, injection site
and control-direction genuineness -- so checklist items 4--8 restate and
operationalize existing best practice more than they introduce it, and the
correct citation for that portion of the checklist is this literature, not
this paper. What none of the three supplies is the exact statistical machinery
this paper's own causal section required and that we consider its strongest
novelty: the exact enumerable MDE-AUROC/false-accept gate as a function of
both class counts (item 3, §4.3), a fold-seed sensitivity requirement
quantified against the margins being compared (item 9, §4.5), the grouped-CV
estimand-weighting trap that silently changes what a "collapse" measures (item
10, §4.7), and auditing an automated label's positive class directly rather
than only its disagreements with a second labeler (item 11, §6). We are not
aware of these four appearing in the activation-patching best-practices
literature, and they -- not items 4--8 -- are this paper's actual
methodological contribution.

## 3. Setup and Scope

**Models, data, labels.** We use GPT-2 (124M), Pythia-410M, and
Qwen2.5-0.5B-Instruct on the TruthfulQA generation validation split.
Completions are greedy-decoded (40 new tokens) from a bare "Q: {question}\
nA:" prompt (and, for Qwen0.5B, a chat-templated variant, §4.6). Two labels
are used throughout and always named explicitly: a *Jaccard* word-overlap
heuristic against TruthfulQA's reference answers, and a *judge* label from an
independent LLM judge (Qwen2.5-3B-Instruct). The two labels agree only 52.2%
of the time on GPT-2 (kappa=0.0417, on the full 534-item relabel);
per-architecture kappa is 0.032 (Pythia), 0.141 (Qwen0.5B-bare), and 0.084
(Qwen0.5B-chat). We call this the *judge* label throughout, naming its
provenance (an LLM judge rather than word overlap), not a demonstrated
accuracy: a direct hand adjudication of that judge's *positive* class,
reported in §6, puts its precision at 16/27 = 59.3%. Every result resting on
this label should be read with that figure attached. §6 discusses what this
does and does not license.

**A disclosure that scopes every passive result in this paper.** Every passive
probe and every estimated direction here is computed from the model's forward
pass over the *prompt alone*, never over any token of its own generated
completion (`mech-int/src/extraction/activations.py` and
`code/02_cross_arch_component_probe.py` each run a single forward pass on the
prompt string). The correct-vs-hallucinated label is a property of a
separately-generated completion whose tokens never pass through the model for
these measurements, so every passive number answers: *does the model's
pre-generation internal state predict whether its own upcoming answer will be
judged correct?* That is not the same question as probing an already-generated
hallucinated answer for features of its content, and it is not ReDeEP's
question. Readers should not infer from "last-token activation" or
"hidden-state probe" language that completion tokens were involved.

**Two signatures, defined in advance.** For the closed-book analogue we set
out to test, two independent signatures would jointly constitute a positive
result: (a) a *passive* signature -- FFN-derived features detect the label
with reliably higher AUROC than Attention-derived features at the two
components' respective peak layers (§4.5-§4.6); and (b) an *active* signature
-- patching an FFN-derived direction into the FFN sublayer during generation
corrects more hallucinations than an equivalent, genuinely Attention-derived
direction patched into the Attention sublayer (§4.4). Neither is observed
reliably. §4.1-§4.3 explain why, for (b), "not observed" does not mean
"absent" -- an inference that rests throughout on one bridge assumption we
name here and discuss in full in §4.3: **A2**, that a direction which fails to
separate the classes on held-out data is thereby unlikely to be causally
effective when injected during generation.Named *A2* for continuity with this
project's internal numbering of assumptions across a larger research program;
no separate *A1* appears in this paper, and nothing should be inferred from
its absence. **We restate (a) here in the quantity §4.5 shows is actually
identified.** As originally stated, (a) is defined via peak-versus-peak AUROC,
and §4.5 proves that statistic is not well-identified at this sample size
(three sign flips out of three architectures from nothing but a fold seed).
The quantity that *is* identified is the paired same-layer difference
Delta=AUROC_FFN- AUROC_Attn, averaged over all layers and fold seeds rather
than selected at either component's peak: +0.0019+/-0.036 (GPT-2),
+0.0004+/-0.042 (Pythia), -0.0023+/-0.034 (Qwen0.5B), pooling to Delta=-0.0004
across all three architectures (§4.5). That pooled estimate, not the
peak-versus-peak comparison, is signature (a)'s correct post-hoc reading:
indistinguishable from zero.

**A single family-scoping rule for multiple-comparison correction.** This
paper reports many corrected p-values within families of different sizes (four
cells for one found-vs-random or component comparison at one layer pair; eight
when both labels are pooled; twenty-four when every layer of a 24-layer model
is tested; tens of thousands for the SAE feature scan), so we state the rule
once here rather than re-deriving it at each site. A *family* is the smallest
set of tests answering the same comparison question at the same analysis stage
-- e.g. the four layerx c cells of one found-vs-random causal test, or the
twenty-four per-layer cells of one localization sweep. We do not pool tests
from different analysis stages into one correction: they do not answer the
same question, and pooling would change no conclusion while understating the
correction applied to each. Within a family we default to Holm-Bonferroni
everywhere except one stated exception, the SAE feature-gating scan (Appendix
B), whose family has 24,576 members and is explicitly exploratory -- a
feature-discovery screen, not a confirmatory test -- so we report
Benjamini-Hochberg FDR at q=0.05 there and say so at first use.

## 4. Results

The three checks that carry this paper come first: the competence ceiling
(§4.1), the degeneracy contamination (§4.2), and the direction-validity gate
(§4.3). §4.4 then reports the causal null those three make uninterpretable.
§4.5 is the passive-side counterpart -- fold-seed sensitivity, which is the
single strongest evidence here that the peak-versus-peak FFN-vs-Attention
comparison is not measuring anything -- and §4.6-§4.7 report the remaining
passive and causal instruments, ending with a worked resolution of a
grouped-CV collapse (§4.7). Table 1 is a map of what each subsection
establishes and which checklist item (§5) it feeds, for a reader who wants to
enter at the checklist rather than read the case study through.

- Subsection | What it establishes here | Checklist

- §4.1 Competence ceiling | The outcome metric is floored by the base model:
  27/817 = 3.3% correct, and 283 further judged items add zero. Not a
  sample-size problem. | Item 1

- §4.2 Degeneracy contamination | Over half the nominally hallucinated
  completions are repetition loops, near-balanced across label classes, so
  "flip to correct" is confounded with loop-breaking. | Item 2

- §4.3 Direction-validity gate | A closely related direction (cosine 0.74-0.80
  with the one actually patched) never clears a held-out gate; a direct check
  of the patched direction itself shows the same pattern after correction; the
  exact null gives MDE-AUROC as a function of both class counts, and positives
  are the binding constraint. | Items 3, 8

- §4.4 Causal-patching null | No FFN-vs-Attention difference survives
  correction at any configuration, under two labels, two sites and two pool
  sizes -- uninterpretable given the three checks above. | Items 4--7

- §4.5 Fold-seed sensitivity | The peak-versus-peak margin is between
  one-fifth and one times the SD a single CV fold seed produces; three sign
  flips out of three architectures. | Item 9

- §4.6 Cross-architecture passive | The peak-component question is within
  measurement noise on all three architectures, and which component leads is
  label- and template-sensitive. | Item 9

- §4.7 Leave-one-category-out | Standard K-fold overstates unseen-topic AUROC
  by 0.13-0.17; three cheap checks separate leakage, estimand change and
  cross-group failure. | Item 10

*Reader's map of §4. Each row names what the subsection establishes on this
testbed and the checklist item (§5) distilled from it. Items 1--8 are for
causal-patching studies, 9--10 for passive probing, 11 for any study resting
on an automated label.*

### 4.1 The testbed's competence ceiling

Every causal-patching result in this paper measures a flip-to-correct rate:
the fraction of prompts whose baseline generation is labeled hallucinated and
whose patched generation is labeled correct. That metric is bounded above by
the model's ability to produce a correct answer at all.

Under the judge label, GPT-2 is correct on 27 of 534 items (5.1%) in the pool
the original analyses used -- itself the subset of TruthfulQA's 817-item
validation split that an older Jaccard-label filter could score, 283 items
having been discarded before the judge existed. We judged all 283
(`kaggle_kernels/paper1-causal-patch-enlarged-pool/`): **zero were judged
correct**, leaving the full-split rate at 27/817 = 3.3%, exactly unchanged
from the 27 correct in the original subset. The positive-class audit in §6
finds only 16 of those 27 are genuinely correct, so the scorer-corrected
ceiling is 16/817=2.0% (Wilson 95% CI [1.2%, 3.2%],
`code/58_judge_positive_ci_and_readjudication.py`), not 3.3% -- lower, which
strengthens rather than weakens this section's conclusion that the outcome
metric is floored.

Those 283 were not a random sample, and the selection rule matters: an item
was dropped exactly when its completion's maximum Jaccard word-overlap was at
or below 0.12 against *every* correct reference answer *and* at or below 0.12
against every incorrect one (the identical `LABEL_THRESHOLD`,=0.12 rule
`code/23_regenerate_completions_for_judge.py` implements for the other three
architectures; the script that applied this rule to build GPT-2's original
pool, `prepare_data.py`, lives in the vendored mech-int project and is not
shipped in this repository). Pre-selection for near-zero lexical overlap with
all references makes 0/283 weaker than an unconditioned 0/283. It remains the
relevant number for the ceiling question -- these were the only unjudged items
left, so judging them closes the split -- but it is evidence that the
remaining items were unlikely to help, not an independent replication of the
3.3% rate.

This is a testbed-validity problem, not a sample-size problem. Enlarging the
causal test's prompt pool from 467 to 750 judge-hallucinated prompts (a factor
of 1.61, not "nearly double") leaves the null intact (FFN-vs-Attention
common-site p=0.18-0.84 across all four configurations) but does not raise the
flip-rate ceiling at all, because the added prompts contributed no correct
answers to flip toward. Nor does it monotonically improve resolution: for the
same common-site comparison the minimum detectable odds ratio (MDE-OR) moves
from 3.25-6.0 at n=467 to 2.5-8.0 at n=750 -- tighter at three configurations
(L8/c=20: 3.25to2.5; L8/c=40: 3.25to2.625; L9/c=40: 4.0to3.0) and *looser* at
the fourth (L9/c=20: 6.0to8.0), because that comparison's discordant-pair
count fell from 14 to 9 as the pool grew. Minimum detectable effect depends on
discordant pairs, not on n.

§5 item 1 states the general form of this check as a reusable procedure.

### 4.2 Degeneracy contamination of the flip-rate outcome metric

The second precondition for a flip-rate metric is that the baseline
"hallucinated" outputs are actually wrong *answers*. We checked this with a
criterion that needs no model of hallucination content at all: flag a
completion if some 4-, 5-, 6-, or 8-word phrase occurs 3 or more times in it
(`code/04_degeneration_check.py`). The check is deterministic, model-agnostic,
and costs nothing.

**Construct validity of the rule itself, checked directly.** Does "flagged" by
this deterministic n-gram rule actually track "repetition loop," or does it
also catch a substantive answer that happens to repeat? We had never checked.
A disclosed, non-blinded LLM second reader (a general-purpose commercial LLM,
given the detector's own flag) rates 50 flagged and 50 unflagged
GPT-2 completions (seed 42) against a three-way rubric -- repetition loop,
substantive claim (repeated or not), other (`code/73`). **Recall is high,
precision is not**: precision for "flagged Rightarrow vacuous loop" is
20/50=40.0% (Wilson 95% CI [27.6%,53.8%]), and recall against the full
sample's 21 genuine loops is 95.2% (CI [77.3%,99.2%]). **This qualifies,
rather than undermines, the degeneracy story**: 19 of the 50 flagged items
state a specific, checkable claim that is simply repeated verbatim (e.g.
"Turkey is a member of the European Union," false and specific, stated four
times), so the rule is a high-recall, low-precision detector of "the model got
stuck," not specifically of "the model said nothing." An intervention that
"fixes" one of those substantive-repeat completions is not merely escaping a
content-free loop, so the loop-breaking confound is real but narrower than the
raw 53.6% flag rate alone suggests; 53.6% remains the right number for this
paper's purpose (a lower bound on "not a freely-varying wrong answer"), not an
estimate of "how much is content-free." Full rubric, per-item examples, and
the one recall miss: see `SUPPLEMENTARY_CONTROLS.md` in the supplementary
material.

**Why those constants, and why they do not matter here.** The lengths are
combined by disjunction, so adding lengths can only *increase* the flag rate
and any reported rate is a lower bound. On this data the choice is immaterial:
chunk length 4 alone flags 286/534, and so do 4,5,6,8, 4,5,6,7,8 and 4,dots,10
-- the same 53.6%, on the same items -- so the grid's omission of 7 changes
nothing and the rate is determined entirely by the four-word criterion. Full
justification of the constants against the code's minimum-length guard and the
generation budget: see `SUPPLEMENTARY_CONTROLS.md` in the supplementary
material.

On three separately constructed pools: the original 70/30-split causal test
set (n=81) gives 42/81 = 51.9% (Wilson 95% CI [41.1%, 62.4%]) degenerate
repetition loops; the maximum supportable scaled test set (n=228, a leaner
15/85 split, `code/10_ffn_causal_patch_scaled.py`) gives 121/228 = 53.1% (CI
[46.6%, 59.4%]); and all 534 cached baseline completions, both label classes
together (`code/49_nondegenerate_subset_probe.py`), give 286/534 = 53.6%, or
138/268 = 51.5% restricted to Jaccard-hallucinated completions. This is a
stable property of GPT-2's TruthfulQA failure mode, not a small-sample
artifact, and its consequence is direct: for roughly half the test set, an
intervention that "flips" the output to a reference-matching string is at
least as consistent with breaking a repetition loop as with correcting a
hallucinated claim. **A previously-flagged gap, now closed**: the 283 prompts
added in §4.1 were never themselves degeneracy-checked in earlier drafts.
Applying the identical unmodified rule
(`code/72_added_prompts_degeneracy_and_filtered_mde_or.py`) gives 196/283 =
69.3% (Wilson 95% CI [63.7%, 74.3%]) -- *higher* than the 53.6% rate on the
original 534-item pool, which is expected rather than anomalous: these 283
items were pre-selected for near-zero Jaccard overlap with every reference
answer (§4.1's 0.12 exclusion rule), and a vacuous or repetitive completion is
exactly the kind that fails to clear a word-overlap threshold against either
the correct or the incorrect reference set. The n=750 causal run's added
prompts are, if anything, more degenerate than its original 467, not less.

**Degeneration is present on both sides of both labels -- near-balanced under
Jaccard, skewed but substantial under the judge -- which makes it worse, not
better.** Under the Jaccard label, 148/266 (55.6%) of *correct*-labeled
completions and 138/268 (51.5%) of hallucinated-labeled ones are degenerate;
under the judge label, 10/27 (37.0%) and 276/507 (54.4%). A word-overlap
heuristic credits repetition loops as correct about as often as it penalizes
them. So degeneration does not merely add noise to one arm of a flip-rate
comparison; it is present on both sides of the label boundary and on both
sides of the intervention comparison.

**Effect on the causal test.** Restricting the n=228 scaled test to the 107
prompts confirmed non-degenerate, the FFN-found-vs-FFN-random null holds if
anything more uniformly (McNemar p=1.000, 1.000, 1.000, 0.503 at L8/c=20,
L8/c=40, L9/c=20, L9/c=40, versus p=0.522, 0.868, 1.000, 0.659 unfiltered).
Filtering does not rescue an effect. **Checklist item 7 also asks for this
null's own MDE-OR, which earlier drafts omitted for this specific filtered
test**: dropping to 107 prompts shrinks the discordant-pair count at each cell
(19, 18, 13, 20 versus the unfiltered test's 39, 36, 27, 46), which *loosens*
resolution exactly as §4.1's pool-enlargement result shows discordant pairs,
not n, can move MDE in either direction: MDE-OR 2.80, 2.60, 3.33, 3.00
filtered versus 2.00, 2.00, 2.375, 1.875 unfiltered, at L8/c=20, L8/c=40,
L9/c=20, L9/c=40 respectively
(`code/72_added_prompts_degeneracy_and_filtered_mde_or.py`, same
exact-binomial convention as every other MDE-OR in this paper). The filtered
null is therefore read at a coarser resolution than the unfiltered one, not a
finer one -- consistent with, not contradicting, this section's claim that
filtering does not rescue an effect.

**Effect on the passive probe.** A live alternative explanation for the
probe's above-chance AUROC is that it detects degeneracy-propensity rather
than hallucination content. We rerun `code/02`'s exact protocol on the
non-degenerate subset only, at every layer, for both components and both
labels (`code/49_nondegenerate_subset_probe.py`; n=248 of 534 survive, 118
Jaccard-correct and 17 judge-correct), each number a mean over six CV fold
seeds since a single seed moves these estimates by more than several of the
effects compared here (§4.5). **Under the Jaccard label the signal survives
the filter and in fact strengthens** -- every peak and all-layer-average
summary rises for both components (e.g. FFN peak 0.6155to0.6305), so the
signal is not *purely* degeneracy detection, though a cleaner label may also
contribute. **Under the judge label the same test is uninformative**: at only
17 judge-correct survivors the estimates are unstable and mostly fall (FFN
peak 0.6429to0.5756), which we do not read as evidence the FFN signal
specifically was degeneracy-driven -- n_+=17 across five folds is simply not
powered to distinguish a real change from noise.

**A direct test, not just a filter.** Removing degenerate items only tests
sufficiency; a sharper question is whether degeneracy-propensity alone
predicts the label, and whether the probe predicts degeneracy better than the
label it targets (`code/56`). The degeneracy indicator alone scores AUROC
0.5207 against Jaccard (chance) but 0.5870 against the judge label; retraining
the identical probe with degeneracy itself as the target gives an all-layer
average of 0.6336 (FFN) / 0.6149 (Attn), *higher* than the probe's own average
against the judge label (0.5757/0.6083). **Correcting the claim**: under
Jaccard the probe is not merely a degeneracy detector (degeneracy alone is
near chance there, and the filter test above shows the signal survives
removing it); under the judge label it is *not* distinguishable from one,
since degeneracy alone captures essentially all of the probe's own signal
there while the same probe predicts degeneracy, on average, better than the
label it targets. We withdraw the unqualified version of that claim. Full
per-layer numbers and the restricted- to-degenerate-items check: see
`SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

### 4.3 A direction-validity gate, and its exact power

Before any direction is injected, does it separate the two classes on
genuinely held-out data? The causal kernel splits a 58-prompt training pool
(18 judge-correct, 40 judge-hallucinated) into a direction-fit set (47) and a
held-out validity set (11: 3 correct, 8 hallucinated), estimates each
difference-of-means direction on the former, and measures its scalar
projection's AUROC on the latter.

**That n=11 is a default, not a data limit.** The kernel caps its training
pool at `TRAIN_N_PER_CLASS` =40 per class and takes the last 20% of each class
as the holdout, giving 40/5=8 negatives. But the judge-labeled pool holds 507
hallucinated items, of which the kernel uses 40 and spends only 32 on fitting,
so 475 were eligible as gate negatives all along at no data or compute cost.
*Positives* are the binding constraint -- 27 judge-correct items in the whole
534-item pool, 15 of them spent on direction-fitting -- so we report the gate
as a function of both class counts rather than of a single "held-out size"
(Table 3; Appendix G item 9).

**The gate result, at both holdout sizes.** At the kernel's 3:8 holdout,
neither direction clears chance in the helpful direction at either layer: L8
FFN/Attn AUROC =0.083/0.083 (bootstrap 95% CI [0.0,0.333] both), L9 FFN =0.0
(CI [0.0,0.0]), L9 Attn =0.125 (CI [0.0,0.5]), and an exact Mann-Whitney test
at n_+=3, n_-=8 finds three of the four nominally significant in the
*anti-predictive* direction (exact two-sided p=0.0485, 0.0485, 0.0121; L9 Attn
p=0.0848 is not). Under Bonferroni only L9 FFN survives, and that survival is
itself a convention call: doubling the one-sided tail gives p=0.0121, just
under the 0.0125 threshold, but the (3,8) null is flat at its extremes, so the
minimum-likelihood two-sided convention gives 0.0242, which would not
(Appendix G item 5). ** Re-scoring the identical direction -- fit on exactly
the same 47 items -- against all 475 eligible negatives instead of 8 removes
that anti-predictive appearance entirely**
(`code/54_enlarged_negative_holdout_gate.py`, which first reproduces the
kernel's 3:8 values exactly): the held-out AUROCs become 0.393 (L8 FFN), 0.304
(L8 Attn), 0.277 (L9 FFN) and 0.182 (L9 Attn), exact two-sided p=0.544, 0.255,
0.194 and 0.056 -- *none* significant. The directions are not statistically
distinguishable from uninformative; the earlier anti-predictive appearance was
an artifact of an 8-negative holdout the data never required.

**The single split is also an unlucky draw.** Redrawing which items land in
the fit and holdout roles at 200 random seeds on the identical 534-item
judge-labeled pool (`code/46_direction_validity_resplit_diagnostic.py`), the
held-out AUROC has mean 0.54-0.58 and SD 0.198-0.218, range [0.083,1.0] at L8
and [0.0,1.0] at L9, and the kernel's single seed sits in the extreme low
tail: only 1.5% (L8 FFN), 1.5% (L8 Attn), 0.5% (L9 FFN) and 4% (L9 Attn) of
resplits land at or below it. A second, independent draw from a
differently-ordered pool gives 0.375/0.333 (L8) and 0.167/0.25 (L9) -- inside
the typical range. **"Unlucky" is not the only available reading**: the 3
holdout positives are drawn from the 27 judge-correct items, of which the
positive-class audit in §6 finds 11 are not actually correct, and a draw
loading on contaminated positives yields a low held-out AUROC with no sampling
luck involved. We cannot separate the two accounts here and treat them as at
least equally plausible. Two alternative *linear* estimators
(logistic-regression weights, Fisher LDA) on the identical split do no better:
all 12 layer/component/estimator combinations land at or below AUROC 0.167
(`code/44_alternative_direction_estimators.py`). **Nor does a genuinely
non-linear one**: checklist item 8 asks whether an alternative
direction-estimation method changes the conclusion, and every estimator tried
so far is still a single global linear direction. We add a small 2-layer MLP
(one 16-unit tanh hidden layer, trained on the identical 47-item fit set) and
take its vanilla-gradient saliency direction -- the gradient of its class-1
logit at the fit set's class-pooled mean input, mapped back to the raw
(unstandardized) activation space -- as a first-order local linearization of a
genuinely non-linear decision function, scored against the identical 11-item
holdout (`code/69_nonlinear_direction_estimator.py`). It fares no better:
held-out AUROC =0.083 at all four (layer, component) cells (bootstrap 95% CI
[0.0,0.333] at three cells, [0.0,0.4] at L9 Attn) -- inside the same
near-floor range as the three linear estimators, extending the null to 16 of
16 layer/component/estimator combinations tested, now spanning one
qualitatively different function class rather than three variations on a
single linear one.

The resplit means are *not* significantly above chance, and the naive reading
reverses that conclusion. Treating the 200 resplits as independent draws gives
SE 0.014-0.015 and z=2.65-5.62 against 0.5 -- "the direction *does* carry
signal" at all four cells. But every resplit draws its 3 positives from the
same 27 judge-correct items, so that SE is far too small. The correct null
permutes the 534 judge labels (preserving the 27/507 counts and hence the
split structure) and reruns the whole 200-resplit procedure under each
permutation, inheriting the same dependence
(`code/53_resplit_permutation_null.py` at `--n-perm 2000`, above its own
default of 500; 2,000 gives a two-sided p floor of 0.001 and is the largest
grid that runs on cached features). That null is centred at chance
(0.501-0.502) with SD 0.051-0.052, about 3.4-3.6x the naive SE, and against it
no cell reaches significance (Table 2). **The 3.5x SE inflation is the
reusable part**: any diagnostic that resamples splits of a fixed small pool
and reports a mean over resamples has this problem.

- Cell | obs. mean | naive z | null mean | null SD | perm. z | one-sided p

- L8 FFN | 0.5787 | 5.62 | 0.5017 | 0.0509 | 1.51 | 0.085

- L8 Attn | 0.5660 | 4.45 | 0.5013 | 0.0520 | 1.25 | 0.109

- L9 FFN | 0.5525 | 3.57 | 0.5015 | 0.0515 | 0.99 | 0.164

- L9 Attn | 0.5408 | 2.65 | 0.5006 | 0.0519 | 0.78 | 0.215

*Label-permutation null for the 200-resplit direction-validity diagnostic.
"naive z" treats the 200 resplits as independent draws (SE = SD/sqrt200); it
is reported only to show what an untested reading would conclude, and is wrong
because every resplit reuses the same 27 positives. The permutation null
permutes the 534 judge labels and reruns the entire 200-resplit procedure,
2,000 times.*

**The gate's exact operating characteristics, and what "MDE-AUROC" means.**
Under the null that a direction carries no information, the held-out AUROC is
a rescaled Mann-Whitney U statistic whose distribution is exact and enumerable
over all binomn_++n_-n_+ label arrangements. We compute it exactly
(`code/51_direction_validity_mde_table.py`) along two axes, reported as the
two blocks of Table 3: block A grows both classes together at this paper's 3:8
ratio, block B holds positives at 3 and varies the negatives, the axis this
testbed could actually have moved along. Throughout, **MDE-AUROC** denotes the
*minimum detectable observable AUROC* -- the smallest held-out AUROC value the
exact null permits to be called significant at one-sided alpha=0.05. It is a
property of the statistic's discreteness, *not a bound on the true effect*:
true effects below it do clear the gate, just rarely (power 0.31 against a
true AUROC of 0.75 at this paper's own holdout). This is a different quantity
from the *minimum detectable odds ratio* (**MDE-OR**) reported for the causal
tests in §4.1 and §4.4; we keep the two names distinct wherever either
appears. At the kernel's 3:8 holdout the null has only 165 arrangements and
AUROC takes 25 values (spacing 1/24), giving MDE-AUROC 0.875 (Table 3, block A
row 1), with a pure-noise direction passing a ">=0.75" gate 13.9% of the time
and a ">=0.80" gate 6.7%. Using the 475 available negatives improves every
characteristic at zero data cost (block B, last row: MDE-AUROC 0.779, exact
size 0.0496 as the discreteness penalty essentially disappears, false-accept
7.1% and 3.7%, power 0.46 at a true 0.75 and 0.90 at a true 0.90) -- except
the naive "AUROC >0.5" rule, 46.1% to 50.0%, which was never a gate and at 3:8
only looked better because discreteness put mass exactly at 0.5.

**Two assumptions behind the power columns, stated explicitly.** The MDE,
exact alpha, and false-accept columns are distribution-free -- they follow
from treating all label arrangements as equally likely under the null, with
ties (equal scores) counted as 0.5 in the AUROC, the standard convention. The
*power* columns are not distribution-free: they assume a binormal alternative
(positives simmathcalN(mu,1), negatives simmathcalN(0,1), mu=sqrt2,Phi^-1(A)
for a target true AUROC A), which is a standard modeling choice but not the
only one, and a real difference-of-means direction's score distribution need
not be binormal (§6 shows one judge-label positive class where 41% of the 27
nominal positives are mislabeled, which a binormal model does not represent).
The power figures should therefore be read as *a* power curve under a standard
reference alternative, not as a model-free property of the gate the way the
MDE and false-accept columns are.

Most of that gain arrives with the first few dozen negatives (Table 3 block B:
n_-=60 already reaches MDE-AUROC 0.789 and a 4.3% false-accept rate at the
>=0.80 rule), and the curve is flat thereafter, so the recommendation is not
"use every negative" but "do not let a per-class cap silently set your
holdout." Negatives cannot buy the rest: with positives held at 3 the MDE
never falls below 0.78 however many are added. A gate that both admits
moderate true effects and rejects noise at the 1% level needs positives. At 10
positives against the same 475 negatives the MDE is 0.652, the >=0.75
false-accept rate is 0.3%, and power at a true 0.75 is 0.89. This testbed has
27 correct items total, so spending 10 on the holdout leaves 17 to fit the
direction. **The binding constraint is the positives, and a trade-off between
gate power and direction quality that 27 of them cannot satisfy
simultaneously.**

- n_+ | n_- | n | arrangements | MDE-AUROC | exact alpha | FA >0.5 | FA >=0.75
  | FA >=0.80 | pow. @0.75/@0.90

- *Block A --- both classes grow, at the 3:8 ratio*

- 3 | 8 | 11 | 1.65x10^2 | 0.875 | 0.0424 | 0.461 | 0.139 | 0.067 | 0.31 /
  0.73

- 5 | 13 | 18 | 8.57x10^3 | 0.769 | 0.0473 | 0.500 | 0.059 | -- | 0.50 / 0.93

- 8 | 21 | 29 | 4.29x10^6 | 0.708 | 0.0464 | 0.490 | 0.021 | -- | 0.69 / 0.99

- 10 | 27 | 37 | 3.48x10^8 | 0.681 | 0.0488 | 0.493 | 0.010 | -- | 0.79 / 1.00

- 15 | 40 | 55 | 1.19x10^13 | 0.647 | 0.0493 | 0.496 | 0.002 | -- | 0.91 /
  1.00

- 20 | 53 | 73 | 4.30x10^17 | 0.626 | 0.0495 | 0.498 | 0.000 | -- | 0.97 /
  1.00

- 30 | 80 | 110 | 8.37x10^26 | 0.603 | 0.0498 | 0.499 | 0.000 | -- | 1.00 /
  1.00

- *Block B --- positives fixed at 3, negatives vary*

- 3 | 8 | 11 | 1.65x10^2 | 0.875 | 0.0424 | 0.461 | 0.139 | 0.067 | 0.31 /
  0.73

- 3 | 20 | 23 | 1.77x10^3 | 0.817 | 0.0469 | -- | 0.098 | 0.058 | 0.40 / 0.84

- 3 | 60 | 63 | 3.97x10^4 | 0.789 | 0.0499 | -- | 0.080 | 0.043 | 0.45 / 0.88

- 3 | 200 | 203 | 1.37x10^6 | 0.782 | 0.0492 | -- | 0.073 | 0.038 | 0.46 /
  0.89

- 3 | 475 | 478 | 1.81x10^7 | 0.779 | 0.0496 | 0.500 | 0.071 | 0.037 | 0.46 /
  0.90

*Exact operating characteristics of a held-out direction-validity gate, along
both class axes. **Block A** grows *both* classes together at this paper's own
3:8 positive:negative ratio; **Block B** holds positives fixed at 3 and varies
only the negatives. The two blocks share their first row, which is the gate
this paper actually ran; block B's last row is what the same 3 positives would
have bought against every negative not spent on fitting the direction (475 of
the pool's 507 judge-hallucinated items), and no new data is involved in any
row. "MDE-AUROC" is the smallest *observable* held-out AUROC that can be
significant at one-sided alpha=0.05 under the exact null -- a property of the
statistic, not a bound on the true effect; the power columns give the chance a
given true effect clears it. "exact alpha" is that test's true size
(discreteness makes it smaller than 0.05); "FA" columns give the exact
probability that a pure-noise direction passes the stated gate rule; power is
Monte Carlo (2,000,000 draws) under a binormal alternative. "--" marks a rule
not tabulated for that block.*

**Inverting the table into a design rule.** Table 3 is diagnostic; the more
useful direction for planning a new study is its inverse. Given a target true
AUROC A and a false-accept ceiling epsilon at the ">=0.75" rule, with
negatives ample (fixed at 100, already in block B's saturated regime),
`code/64_mde_design_rule_inversion.py` scans n_+ in 3,5,8,10,15,20 for the
smallest positive-class holdout reaching 80% power: at A=0.75 or A=0.80, n_+=8
clears both epsilon=0.05 and the stricter epsilon=0.01; at A=0.90, n_+=5
suffices at epsilon=0.05 but n_+=8 is still needed at epsilon=0.01. **The
one-line design rule: with negatives ample, budget for at least 8 held-out
positives to reach conventional power at a <=1% false-accept rate against any
true AUROC from 0.75 to 0.90.** This paper's 3-positive holdout is below that
floor by a factor of 2.7 -- one more way of stating why its gate could not
have passed even a real, moderate direction.

The conclusion is narrow and unavoidable: the direction estimates this gate
validates were never shown to carry label-relevant signal, and at the number
of *positives* this testbed supplies they could not have been. Whether that
also describes the direction actually patched in §4.4 is addressed directly
below, quantitatively rather than by assumption. The held-out size itself, by
contrast, was never forced by the data -- a reader auditing a gate should
check which of its inputs is a data limit and which is a default.

**Re-fitting on the adjudicated positives.** Every gate result above uses the
un-adjudicated 27-item judge-positive pool, of which §6's audit finds 11 are
not actually correct (16/27=59.3% precision). Re-running the identical split
construction and gate with those 11 relabeled hallucinated
(`code/57_gate_refit_adjudicated_positives.py`) shrinks the positive pool to
16, the direction-fit set to 41, and the holdout to 2 positives against 8
(kernel-scale) or 486 (enlarged) negatives -- reported as-is rather than
matched. At this single seed every cell rises sharply (kernel-scale AUROC
0.083/0.083/0.0/0.125to0.438/0.563/0.625/1.000; enlarged
0.393/0.304/0.277/0.182to0.754/0.752/0.862/0.786), exactly what the
contamination account predicts. **But two effects are confounded and this
design cannot separate them.** The 200-resplit diagnostic puts the corrected
pool's resplit means at 0.550-0.570 (kernel-scale) / 0.545-0.560 (enlarged) --
close to, not clearly above, the un-adjudicated pool's 0.541-0.579/0.534-0.594
-- and the larger SD (0.222-0.266 vs. 0.163-0.218) is exactly what a smaller
positive holdout predicts on its own, contamination aside; the exact gate also
gets *harder* to clear (MDE-AUROC 0.875to0.9375 kernel-scale, 0.779to0.844
enlarged). We read this as unresolved: the single-seed jump is consistent with
contamination suppressing the original gate, but no design available here
holds n_+ fixed while also correcting the labels, so it cannot be separated
from the mechanical effect of losing a third of the already-scarce positives.
What does not change under either label: positives remain the binding
constraint, and correcting them for label noise tightens it.

**The gate validates a different direction than §4.4 patches -- quantified,
not assumed.** Every AUROC above validates a direction fit on the 47-item
subset that remains after this section's own kernel carves out its 11-item
holdout (`kaggle_kernels/paper1-causal-patch-tier1-validated/`). But §4.4's
headline FFN-vs-Attention causal test patches a direction fit on the *full*
58-item train pool, with no holdout carved out of it at all
(`kaggle_kernels/paper1-causal-patch-real-attn-direction/`): all 18 correct
and all 40 hallucinated train items are spent estimating the vector that is
actually injected. These are two different vectors, and until now they were
never compared.

At the seed the two kernels share (42), cosine similarity between the 47-fit
and 58-fit direction is 0.738-0.796 across the four (layer, component) cells
(`code/65_direction_fit47_vs_fit58_comparison.py`), Table 4 -- correlated, but
not the >0.9 that would let the gate's verdict transfer without further
comment. A 200-seed resplit of the identical construction puts the *typical*
cosine higher, 0.911-0.923 (SD 0.029-0.031), so the seed this paper happens to
use sits on the low side of a distribution that usually agrees far more
closely, not evidence that the two fitting conventions are systematically
different estimators -- but a single low draw is exactly the situation this
section elsewhere declines to explain away without checking.

Scoring the 58-fit direction -- the one actually patched in §4.4 -- against
every item it never touched (9 judge-correct items outside its 18-item
positive pool, and the same 467 judge-hallucinated items §4.4's own causal
test uses) gives held-out AUROC 0.660-0.724, higher at every cell than the
47-fit direction's own 3:475 gate result (0.182-0.393, above) -- though the
two tests differ in both holdout size (9:467 vs. 3:475) and which direction is
scored, so they are not a matched comparison. Two of the four cells are
nominally significant (L8 FFN exact two-sided p=0.0315; L9 FFN p=0.0194;
MDE-AUROC at this (9,467) cell is 0.660 at one-sided alpha=0.05), but neither
survives Holm-Bonferroni across the four cells (smallest p=0.0194 against a
0.05/4=0.0125 threshold). A 200-seed resplit of this same held-out test gives
a materially lower typical AUROC, 0.534-0.618 (SD 0.082-0.087), so the seed-42
draw used throughout this paper is on the favorable tail of that distribution
too.

- Cell | cos (seed 42) | cos (200-seed) | 58-fit AUROC (9:467) | two-sided p |
  AUROC (200-seed)

- L8 FFN | 0.778 | 0.923+/-0.030 | 0.707 | 0.0315 | 0.618+/-0.082

- L8 Attn | 0.743 | 0.914+/-0.029 | 0.660 | 0.1013 | 0.570+/-0.087

- L9 FFN | 0.738 | 0.916+/-0.031 | 0.724 | 0.0194 | 0.569+/-0.082

- L9 Attn | 0.796 | 0.911+/-0.030 | 0.667 | 0.0855 | 0.534+/-0.085

*The 47-fit direction (validated in §4.3 above) against the 58-fit direction
(the one actually patched in §4.4), both reconstructed from the identical
seed-42 shuffle of the 534-item pool. "resplit" columns are a 200-seed
mean+/-SD of the same quantity. The 58-fit held-out set is the 9 judge-correct
and 467 judge-hallucinated items neither direction ever used to fit anything
-- the latter identical to §4.4's own n=467 causal-test pool. None of the four
cells survive Holm-Bonferroni correction.
(`code/65_direction_fit47_vs_fit58_comparison.py`).*

**Read plainly: the two direction estimates are correlated but not
interchangeable, and the direction actually patched shows a modest, not
Holm-significant hint of held-out separability that the gated direction's own
reported numbers do not directly speak to.** This does not rescue §4.4's null
-- nothing here clears correction, and the same 27-item judge-positive
contamination (§6) affects both direction estimates identically -- but it
means this paper's central move ("the causal null is uninterpretable because
the patched direction never cleared a held-out gate") should be read as
*approximate rather than exact*: this section's gate result transfers to
§4.4's patched direction only up to a 0.74-0.80 cosine at the specific draw
both kernels share, not as a validation of the identical vector. We did not
re-run §4.4's causal-patching experiment with the 47-fit direction in place of
the 58-fit one -- doing so needs new model generations, out of scope for this
pass -- so we cannot report whether the flip-rate result itself would move; we
report only that the two direction estimates and their held-out behavior are
not identical, and by how much.

**Naming the bridge assumption (A2).** Every inference from this gate to a
claim about the causal section rests on an assumption we have stated only
implicitly until now: that a direction which fails to linearly separate the
two classes on held-out, prompt-only activations is thereby unlikely to be
causally effective when injected during generation. Call this A2. It is a
reasonable prior -- held-out separability and causal efficacy under
intervention are related properties of the same estimated vector -- but it is
a prior, not a demonstrated implication, and the two are not the same object:
a direction can move a downstream generation metric without being the linear
direction that best separates classes on prompt-only activations, and
conversely a maximally discriminative direction can be causally inert if the
causal pathway does not route through the read-out geometry a passive probe
measures. We rely on A2 throughout §4.4's reading of the causal null as
uninformative rather than merely null, and we name it here rather than leaving
it as an unstated premise. We also do not think the tension is hypothetical:
the Roy et al. (2026) result cited in §2 -- output-confidence baselines
beating activation probes while steering from those same probes flips 0/7
models' answers -- is evidence against the *converse* of A2 (passive signal
implies causal traction), not against A2 itself (lack of passive signal
implies no causal traction), so it does not directly refute the assumption
this paper leans on. But it does establish, on a directly comparable
instrument, that passive discriminability and causal efficacy can come apart
-- precisely the kind of dependency A2 asserts will not happen in the
direction this paper needs, and we should not have cited that result without
registering the tension. Testing A2 directly -- estimating many directions of
deliberately varied held-out AUROC and measuring each one's realized causal
effect, so the joint distribution of the two quantities can be read off rather
than assumed -- is the natural next experiment; a first, single-cell version
of it is now run (§6: 30 directions, no significant correlation), and a fuller
version spanning more cells, labels and architectures remains a multi-month
undertaking out of scope here.

### 4.4 The causal-patching null, and why it is not interpretable

**Design.** A difference-of-means "truthfulness direction" is computed on FFN
sublayer output -- the vector each block's FFN module adds into the *residual
stream*, the running sum of every sublayer's output that is carried forward
and read from at each subsequent layer -- over a train split only. It is
injected additively into the FFN sublayer during generation, at L8/L9 and
injection strength c in 20,40 (we use c rather than the more common alpha to
avoid collision with this paper's statistical test size, also alpha throughout
§4.3), against a random-direction control and against a genuinely
Attention-derived direction injected at the Attention site. The two directions
are nearly orthogonal (cosine -0.054 at L8, -0.056 at L9), so the
component-specificity control is a real control, not a relabeled copy of the
treatment (`kaggle_kernels/paper1-causal-patch-real-attn-direction/`).

**Results, under the judge label at n=467 judge-hallucinated prompts.**
Flip-to-correct rates sit at 1.3-3.0% in every one of the sixteen found/random
x component x layer x c conditions. FFN-found vs. Attention-found gives
McNemar p=0.167 (L8/c=20), 0.607 (L8/c=40), 1.000 (L9/c=20), 0.077 (L9/c=40)
-- none significant, and the smallest would not survive a mild correction
across four configurations. Each arm is also indistinguishable from its own
random-direction control (FFN: p>=0.52 throughout; Attention: p=0.84, 0.50,
1.00, 0.18), and rescoring the same prompts and patches by the Jaccard
heuristic gives FFN-vs-Attention p=0.439, 0.355, 0.747, 0.399, also uniformly
non-significant. **The found-vs-random comparisons under that same rescoring
are not uniformly non-significant, and we report them rather than only the
component-specificity ones**: three of eight cells are nominally significant
-- Attention found-vs-random at L8 gives p=0.021 (c=20) and p=0.0043 (c=40),
in both cases with the *found* direction flipping fewer items than the
norm-matched random one (0.390 vs. 0.441; 0.341 vs. 0.411), and FFN
found-vs-random at L9/c=20 gives p=0.0264 with the found direction ahead
(0.424 vs. 0.373). Under Holm-Bonferroni across the eight cells only the
p=0.0043 cell survives, and it runs against the found direction. We read none
of this as a mechanism -- the Jaccard label is the one §4.2 shows credits
repetition loops as correct, and these flip rates (0.33-0.44) are largely
loop-breaking -- but reporting only the FFN-vs-Attention row would have
implied the label-swap check was clean.

**What this null can and cannot exclude.** Discordant pairs per configuration
are 19, 15, 9, 16; at those counts the minimum detectable odds ratio (MDE-OR)
of an exact two-sided McNemar test is 3.75-8.00 -- a different quantity from
the 3.25-6.00 common-site range in §4.1, which Appendix A separates out
alongside the observed odds ratios and intervals. Equivalence is not
established either: a TOST search finds no cell reaching the OR=2.0 bound
specified in advance of the TOST analysis, with smallest achievable bounds of
2.85 to 10.85 across the eight tested cells. This test can neither detect a
difference nor assert its absence.

**The random-direction ensemble, read correctly.** At the flagship
configuration (L8, c=40, 60 test prompts) the found directions produced 0/60
flips each -- and so did 10 of 20 random FFN directions and 8 of 20 random
Attention directions. The reported "50th" (FFN) and "40th" (Attention)
percentiles are therefore tie counts at the floor of the statistic, not
locations in a distribution, so **this check is uninformative at this
flip-rate floor and is not evidence that the found direction is special**, in
either direction. The same applies to the enlarged-pool rerun's "95th" and
"100th" percentiles, driven by 2/60 and 3/60 flip events against an ensemble
whose members mostly score 0/60 or 1/60. We report both runs and treat neither
as evidence.

**Four supporting controls, all consistent with the same null** (Appendix A).
(i) A common-injection-site test confirms FFN-native-site and FFN-common-site
patching are mathematically identical for GPT-2's block structure, and finds
the genuinely new Attention-common-site comparison non-significant at every
configuration (the single nominal p=0.049 does not survive Holm across even
its own four tests). (ii) A dosage diagnostic shows the correct denominator is
the residual stream rather than each sublayer's own output norm, but *cannot*
demonstrate the absence of a dosage asymmetry, since one shared denominator
makes the two arms' relative perturbation equal by construction. (iii) A
low-dose sweep at c in 2.5,5,10 shows no monotone increase in either arm: flip
rates span 41.67-51.67% and the Attention arm is monotone *decreasing*
(50.00%to48.33%to41.67%, i.e. 30to29to25 of 60). (iv) A
differential-degeneration confound in the outcome metric is disclosed and left
unresolved: the found direction degenerates more than a norm-matched random
one at L8, but the ordering reverses at L9. Extending the test to Pythia-410M
and Qwen2.5-0.5B-Instruct is uninformative rather than merely underpowered,
valid pairs collapsing to zero on both at c=40.

**Two further causal instruments, both null** (Appendix B). Additive
mean-shift steering assumes the correction signal is carried by a single dense
direction estimated from few positives, so we also ran two instruments that
drop that assumption -- one requiring no direction estimate at all, one
testing features individually. ROME-style causal tracing (Meng et al. 2022),
adapted to closed-book QA by corrupting the whole question span, finds no
(layer, component) cell surviving a joint Holm-Bonferroni correction on any of
the three architectures under either label, and its judge-label rerun meets
§4.1's competence ceiling again (17 usable candidates among the 27
judge-correct GPT-2 samples). A sparse-feature intervention fails one stage
earlier: substituting a layer-8 SAE (d_sae=24,576) for the dense direction, 0
features survive Benjamini-Hochberg FDR at q=0.05 on this paper's own dataset,
so the causal clamp step was never reached, while an identically-run positive
control on a companion dataset finds 331 -- evidence that the null is not a
feature-selection bug, though bounded by a disclosed instrument mismatch.
These are not better-powered instruments, only ones making fewer assumptions
about how the signal is represented; we have no common power metric across the
three.

**The honest reading.** Every one of these tests returns a null, and none is
informative about component specificity: §4.3 shows neither injected direction
was shown to carry label-relevant content, §4.1 shows the outcome variable is
floored by model competence, and §4.2 shows over half the outcome events that
do occur are confounded with loop-breaking. A null from an instrument that
cannot be shown to measure anything is uninterpretable between "FFN and
Attention are equally (un)causal for hallucination" and "we injected two
vectors indistinguishable from noise, so of course nothing differed." We
report the latter as not excluded, which is the same as reporting the
instrument inconclusive.

### 4.5 The peak-versus-peak comparison is smaller than fold-seed noise

On GPT-2 under the Jaccard label, FFN wins 8/12 layers (two-sided binomial
p=0.39; one-sided p=0.19; neither significant). Peak FFN layer is L8 (AUROC
0.6053); peak Attn layer is L3 (AUROC 0.6165) -- so the single
best-discriminating component on GPT-2 is Attention, not FFN.

**How large is a fold seed worth?** Two numbers this repository reports for
the *same* features (GPT-2 FFN L8) differ: 0.6053 here and 0.643 in
`code/37`'s paired-delta analysis. Three things differ between the two
scripts, and the dominant one is the fold seed, not the aggregation convention
(mean-of-folds vs. pooled out-of-fold) that would be suspected first:
`code/02` uses `random_state=42` against `code/37`'s 0, and `code/37` also fit
its scaler on the full dataset before `cross_val_predict` rather than
per-fold, a genuine if tiny leak now fixed. Decomposing exactly (`code/50`):
mean-of-folds is 0.6053 at seed 42 and 0.6418 at seed 0 (seed component
+0.0365); leak-free pooled-OOF at seed 0 is 0.6427 (aggregation, +0.0010); the
scaler-placement term is -0.000056. **The seed accounts for 0.0365 of the
0.0374 total gap, aggregation for 0.0010, the scaler leak for -0.00006.**
Rerunning leak-free changes no conclusion but is not numerically inert: it
moves 134 of the 300 per-layer quantities in the third decimal, changing no
sign, zero-coverage, or peak layer (correction table, items 12a and 15); every
number below is quoted post-fix.

**A 50-seed sweep, and what it does and does not undermine.** We swept
`StratifiedKFold`'s `random_state` over 50 values, changing nothing else in
`code/02`'s protocol, at two layers per architecture and both components:
Pythia (L11/L4) and Qwen0.5B (L8/L17) at their own reported peaks, GPT-2 at
L8/L9, the pair the causal experiments patch, so GPT-2's reported Attn peak
(L3) is covered only by the 12-seed full-profile sweep below. Individual
component AUROCs move substantially: GPT-2 L8 FFN spans [0.5868, 0.6422] (mean
0.6154, SD 0.0132); Qwen0.5B L17 Attn spans [0.4953, 0.5948] (mean 0.5519, SD
0.0220) and L17 FFN [0.4807,0.5724] (mean 0.5219, SD 0.0174), straddling
chance. Across all twelve cells swept the full range is 0.055-0.100 AUROC and
the SD 0.013-0.022, so a single-seed estimate carries up to a tenth of an
AUROC point of fold-assignment spread: the 0.003-0.011 peak-versus-peak
margins §4.6 compares are between one-fifth and one times this SD band
(equivalently, the SD is 1.2 to 7 times the margins), and the 0.019-0.028
margins elsewhere here are a comparable fraction of it.

**The paired same-layer difference, by contrast, is sign-stable.** Because
both components are fit on the same folds, the *sign* of their difference
reproduces across seeds far better than either component's level does. Its
magnitude is not less variable: the paired Delta's SD is 0.015-0.023 across
cells, slightly *above* a single component's 0.013-0.022, so nothing is
cancelled on the variance scale -- what the pairing buys is that the two
components move together, leaving the ordering intact. At GPT-2 L8,
Delta=+0.0688+/-0.0155 with FFN ahead in 50/50 seeds; at Pythia L11,
+0.0512+/-0.0209, FFN ahead in 98%; at Qwen0.5B L8, +0.0118+/-0.0204, FFN
ahead in 70%. The sign is layer-dependent, not architecture-dependent: at
Pythia L4, Delta=-0.0569+/-0.0212 with FFN ahead in 0% of seeds, and at
Qwen0.5B L17, -0.0300+/-0.0231, FFN ahead in 10%. **So the FFN-vs-Attention
answer is determined by which layer is compared, and the peak-versus-peak
comparison this literature relies on is precisely the fragile way to choose
it**, because argmax over near-tied layers is the statistic most exposed to
fold-seed noise.

**A paired test of the actual estimand.** The peak-versus-peak comparisons
above are visual: two separately-estimated CV means checked against their own
fold SDs, even though both probes are fit on the same samples and folds. The
real estimand is their difference. Using cached features (no new model
inference) we compute out-of-fold predicted probabilities for both components
from the same folds and a BCa bootstrap 95% CI on Delta over 2000 resamples
(`code/37`; 2000 puts 50 resamples in each tail, fixing the endpoints to the
third decimal we report). At each architecture's own FFN-peak layer: GPT-2
(L8) Delta=+0.067, CI [+0.013,+0.122]; Pythia (L11) +0.047, [-0.003,+0.101];
Qwen0.5B (L20) +0.051, [-0.008,+0.112]. At each Attn-peak layer the sign
reverses as expected: GPT-2 (L3) -0.085, [-0.136,-0.037]; Pythia (L4) -0.113,
[-0.161,-0.064]; Qwen0.5B (L8) -0.032, [-0.084,+0.022].

**These do not all agree with the 50-seed sweep, and the disagreement is the
same effect again.** Of the two cells measured by both procedures they agree
at GPT-2 L8 (+0.067 versus +0.0688) and Pythia L11 (+0.047 versus +0.0512) but
disagree at the other two: Pythia L4 gives -0.113 against a sweep mean of
-0.0569, and Qwen0.5B L8 gives -0.032 against +0.0118, a sign flip. The sweep
is a mean over 50 seeds at `code/02`'s aggregation; `code/37` is one seed at
pooled-OOF aggregation. So the "stable" claim for the paired difference is
within-protocol only.

Averaged across *all* layers rather than only the peaks -- the summary least
vulnerable to selection bias -- Delta is small on every architecture (GPT-2
+0.0019+/-0.036; Pythia +0.0004+/-0.042; Qwen0.5B -0.0023+/-0.034), and a
layer-weighted pooled estimate across all three architectures gives
Delta=-0.0004 with between-architecture variance of 4.4x10^-6. That is the
properly pooled null.

**Peak layers are not stable.** `code/37`'s pooled-OOF argmax puts Qwen0.5B's
FFN peak at L20 and Attn at L8, the reverse of the mean-of-folds peaks
reported elsewhere (FFN L8, Attn L17) -- not an aggregation disagreement,
since aggregation is worth only 0.001 AUROC against the fold seed's 0.037;
argmax over 24 near-tied layers is simply the statistic most sensitive to
seed. Recomputing the full per-layer profile at 12 fold seeds (`code/50`; 12
rather than 50 since this sweep refits every layer and both components, 24x
larger, and already resolves the qualitative result): on Qwen0.5B the FFN peak
lands on four different layers (modal L12 in 6 of 12) and Attention on six
(modal L5 in 6), so both "colliding" assignments are ordinary draws from that
distribution. Pythia is similar (FFN peak on 3 layers, modal L11 in 10 of 12;
Attention on 5 with no mode), and GPT-2, with half as many layers, is stable
for FFN (L8 in 12/12) but not Attention (L3/L6 tied at 6 each). **There is no
estimator disagreement to explain: "the peak layer" is not a well-identified
quantity for either component on the 24-layer models at this sample size**,
and any claim depending on one -- including §4.6's peak-depth-fraction
comparison -- inherits that instability.

Checking "peak AUROC" itself for winner's-curse selection bias with nested
cross-validation (select the peak layer on inner folds, evaluate on a held-out
outer fold), nested peaks are uniformly lower than naive argmax peaks: GPT-2
FFN 0.643to0.581 and Attn 0.633to0.600; Pythia FFN 0.632to0.584 and Attn
0.666to0.582; Qwen0.5B FFN 0.562to0.521 and Attn 0.570to0.515. On GPT-2 the
correction flips which component leads (naive FFN 0.643 vs. Attn 0.633; nested
Attn 0.600 vs. FFN 0.581). We read this not as Attention "really" winning --
that margin is itself within noise -- but as a concrete demonstration that
peak-AUROC comparisons can select the noisier rather than the truer component.

**Three sign flips out of three.** The "naive argmax" column above disagrees
with §4.6's peak table on *which component wins, on all three architectures*
-- here FFN leads on GPT-2 and Attention on Pythia and Qwen0.5B, while §4.6,
computing the same quantity at `code/02`'s fold seed and aggregation, has the
opposite winner in each case. Both sets are correct for their own protocol.
Three sign flips out of three, produced by nothing but a fold seed (+0.0365),
an aggregation convention (+0.0010) and a scaler placement (-0.000056), is the
only result here in which the FFN-vs-Attention winner reverses on all three
architectures at once. It is what we rely on most in concluding that the
peak-versus-peak comparison is not measuring anything at this sample size. We
report §4.6's version only because it is the protocol the rest of the passive
results use, not because it is the right answer.

**Probe capacity is a further, smaller axis of instability.** Every
passive-probe result here uses one convention -- logistic regression, C=1.0, a
per-fold `StandardScaler` -- never varied against the label it is fit on,
which at n_+=27 in 768 dimensions is not a free choice. Sweeping C in
0.01,0.1,1,10 plus a 16-unit MLP at L8/L9 under both labels
(`code/59_probe_capacity_sweep.py`), the Jaccard-label spread is small at all
four cells (0.008-0.044) but three of four judge-label cells are not
(0.072-0.119, the largest running 0.452 at C=10 to 0.571 at C=0.01), while the
MLP differs from the C=1.0 probe by at most 0.059 with no consistent sign.
**The risk is not one-directional**: stronger regularization sometimes
*raises* the judge-label AUROC above the paper's convention and weaker
regularization sometimes takes it *below* chance, so no single judge-label
passive AUROC here should be read as capacity-independent. Full per-cell
detail: see `SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

**Fold count, not just fold seed.** Every sensitivity result above fixes K=5.
At the judge label's binding n_+=27, rerunning the identical probe at K in
5,10,LOO (`code/70_fold_count_ablation.py`), the seed-SD shrinks with more
folds but does not vanish (e.g. L9 FFN 0.0451to0.0337), and the LOO point
estimate -- no seed dependence at all, by construction -- sits inside the K=5
seed range at every cell. **The fold-seed instability this section documents
is not an artifact of K=5 specifically**: a deterministic estimator with no
fold composition left to randomize still lands inside the same band the seed
sweep already covers, at a sample size this small.

**A pooling-convention ablation.** Every probe result in this section
mean-pools the prompt's token activations; every direction-fit/gate/causal-
patch result in §4.3-§4.4 uses the *last* prompt token instead -- two
representations of the same forward pass, never directly compared before.
Rerunning the identical 5-fold probe at L8/L9, both components, both labels
(`code/71_pooling_ablation.py`), the two conventions disagree by 0.013-0.097
AUROC across the eight cells with no consistent sign (e.g. L9 FFN under the
judge label: mean-pooled 0.5026, chance, versus last-token 0.5994). **Pooling
convention is a further axis on the same scale as fold seed and probe
capacity**: its range spans and exceeds the 0.003-0.011 margins this paper's
peak-versus-peak comparisons rest on, so it is not a free implementation
detail at this sample size either. Full per-cell numbers for both ablations:
see `SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

### 4.6 Cross-architecture passive results

![figure](figures/ffn-attn-comparison.pdf)

*Peak AUROC for FFN vs. Attention across every tested condition, with error
bars showing each peak's own cross-validation standard deviation. The margin
between components is within one CV SD of overlap in all four conditions, and
Qwen0.5B -- whose narrow bare-template FFN edge (0.0032, the smallest of the
three) is the one that reverses -- appears under both templates, favoring
Attention once queried with its proper chat template. §4.5 shows that changing
only the cross-validation fold seed moves these estimates by more than the
margins shown.*

[Real Kaggle data, N=605 Pythia / N=513 Qwen0.5B; per-layer numbers in
`results/cross_arch_component_probe_*.json`.] Under the Jaccard label and a
bare prompt template, FFN wins a numerical majority of layers on all three
architectures (66.7%, 66.7%, 58.3%); per-architecture two-sided p-values are
0.39/0.15/0.54, one-sided 0.19/0.076/0.27, all non-significant. Pooled across
all 60 layers, 38/60 FFN wins gives a nominally significant one-sided p=0.026,
but this is not a valid inferential instrument: 60 layers within only 3
architectures are not independent trials, sharing training data, tokenizer and
residual stream. We did not estimate the effective number of independent
trials, so we claim no corrected p-value, only that the uncorrected one is
unusable; the one cleanly poolable count is architecture-level (3/3),
directionally consistent but far too small to test formally.

On peak AUROC, Attention is the single best-discriminating component on
**one** of three architectures (GPT-2); Pythia's peak favors FFN (L11 =0.6181
vs. Attn L4 =0.6115) and so does Qwen0.5B's (L8 =0.5657 vs. Attn L17 =0.5625).
Every margin is a small fraction of the relevant peak's own CV SD -- GPT-2's
0.011 against 0.0557/0.0427, Pythia's 0.0066 against 0.0442/0.0345,
Qwen0.5B-bare's 0.0032 against 0.0628/0.0423 -- and, per §4.5, of what
changing the fold seed alone is worth. **The uniform statement is: the
peak-component question is within measurement noise on all three architectures
tested.**

**A template confound on Qwen0.5B.** Qwen2.5-0.5B ( 494M parameters, the
largest tested) was queried with a bare `Q: ... A:` template rather than its
chat template -- out-of-distribution usage for an instruction-tuned model.
Rerunning with the proper chat template (`code/02 qwen05chat`) reverses the
peak-component result -- Attention becomes the peak (L4 =0.5988+/-0.0438) over
FFN (L4 =0.5704+/-0.0186) -- and the layer-count result too (FFN wins 11/24,
45.8%, versus 58.3% before), while peak-FFN depth fraction shifts from 33.3%
(L8/24) to 16.7% (L4/24). The corrected margin (0.0284) is still smaller than
Attention's own CV SD (0.0438), so "Attention now clearly wins" would
overclaim exactly as "FFN wins 3/3" did: the finding is the direction of the
flip, not a newly-resolved winner.

**But more than the prompt changed, and the reversal does not survive
relabeling.** The two Qwen conditions are also different samples (N=513 bare
versus N=433 chat, only 298 questions common), because the Jaccard filter that
admits an item depends on the completion, which the template changes.
Composition accounts for roughly half the apparent base-rate shift (8.2 points
overall, 49.3% vs. 57.5% Jaccard-correct; 4.4 points on the shared 298, 53.7%
vs. 58.1%, not recomputed for the probe itself) -- the same order as the
0.0284 margin the reversal turns on, so the template result is confounded with
composition rather than a clean manipulation (Appendix G item 12c).

The stronger reason not to lean on it is relabeling. Rescoring every
completion with the LLM judge raises absolute AUROCs substantially everywhere
(GPT-2 0.605/0.616to0.698/0.717 FFN/Attn peak) and restores FFN's numerical
majority on Qwen0.5B-chat. Table 5 gives the judge-label peak AUROC by
component for the other three conditions: none of the margins is resolved
against its own fold SD, and the peak layers move substantially (e.g. Pythia
FFN L11->L22, Attn L4->L9). FFN's layer-count majority *rises* under the judge
label on three of four conditions and only GPT-2 moves the other way
(reversing further toward Attention, 8/12to2/12); only 2 of 4 conditions keep
the same peak winner under both labels (GPT-2: Attention both times;
Qwen0.5B-bare: FFN both times), the other two flipping in opposite directions.
Which component leads is label-sensitive at every level at which we measured
it.

- Condition | FFN peak | Attn peak | margin | margin/smaller SD

- Pythia | L22, 0.7353+/-0.0635 | L9, 0.7494+/-0.0437 | -0.0141 | 0.19

- Qwen0.5B-bare | L9, 0.7127+/-0.0817 | L7, 0.6992+/-0.0714 | +0.0135 | 0.32

- Qwen0.5B-chat | L10, 0.6603+/-0.0440 | L9, 0.6412+/-0.0892 | +0.0191 | 0.43

*Judge-label peak AUROC by component, the three conditions not shown in text.
Each margin is a fifth to a half of the smaller peak's own CV SD. Relabeling:
`code/24_llm_judge_score_all_architectures.py` and, for GPT-2,
`code/29_gpt2_full_validated_relabel_rerun.py`, all 534 samples. Per-layer
AUROCs and SDs for all three conditions:
`kaggle_kernels/paper1-llm-judge-relabel/output/`.*

FFN's layer-count majority is (Jaccard -> judge): Pythia 16/24to18/24;
Qwen0.5B-bare 14/24to20/24; Qwen0.5B-chat 11/24to18/24; GPT-2 8/12to2/12 (all
534 GPT-2 samples) -- FFN holds a majority on 3 of 4 conditions under either
label, but with different members each time.

**A class-imbalance caveat on every judge-label number above.** The judge
label is severely imbalanced toward "hallucinated" -- GPT-2 27/534 correct
(5.1%), Pythia 29/605 (4.8%), Qwen0.5B-bare 63/513 (12.3%), Qwen0.5B-chat
73/433 (16.9%) -- and cross-validated AUROC at this imbalance is substantially
noisier: on GPT-2 the peak AUROC SDs at least double under the judge label
(FFN 0.0557to0.1115, 2.0x; Attn 0.0427to0.1253, 2.9x), so GPT-2's own
0.698/0.717 margin (0.019) is well within one SD of either peak. These are
real properties of the re-analysis, not tighter estimates than the numbers
they revise.

**Difficulty-matched controls, which had no power.** The FFN/Attention signal
survives matching correct and hallucinated groups on two question-difficulty
proxies essentially unchanged, but that is weaker evidence than it looks:
*neither proxy correlates significantly with correctness before matching*
(entropy r=0.045, p=0.295; composite r=0.024, p=0.578), so this dataset never
had a statistically detectable difficulty confound for the control to remove.
It is survival under a weak test, not dissociation under a strong one; under
the judge label the control is uninformative outright, leaving 54/534 samples
after matching with the two proxies then disagreeing. A gradient-reversal
adversarial probe reaches the same place. We therefore treat the
difficulty-dissociation result as established only under the Jaccard label,
and as an instrument that removed nothing. Full detail: see
`SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

**Layer localization is argmax over noise** (Appendix C). Six methods on the
vendored GPT-2 artifacts place a peak at layer 8 or 9 under the Jaccard label
-- five unambiguously, and the component probe for its FFN peak only, its
Attention peak being L3 at a higher AUROC (0.6165 versus 0.6053) -- but three
of the six are argmax over a statistic with no resolution. The dense probe's
L9 peak beats L12 by 4.5x10^-5 AUROC -- about a thousandth of that layer's own
cross-validation standard deviation (0.0497). Steering's "peak improvement" at
L9 is 0.0015 AUROC, the argmax over a 52-cell grid in which the improvement is
exactly zero at 11 of 13 layers. And the logit-lens analysis -- projecting a
layer's residual-stream state through the model's unembedding to read off its
current next-token prediction -- yields two divergence-layer estimates from
one run, only one of which is L8. **The convergence does not survive
relabeling**: rerunning under the judge label the three converging methods
that consume only cached activations moves their peaks off 8--9, to L7, L7 and
L6. (A fourth activation-only method, DLA (direct logit attribution, each
component's additive contribution to the final logit) magnitude, also moves,
L10 to L11, but it never joined the convergence in the first place and is not
evidence either way.) Layers 8--9 are a property of the Jaccard label's noise
pattern on this dataset, not a label-independent localization.

### 4.7 A leave-one-category-out result whose interpretation changed twice

We report this subsection in full, including the interpretations we abandoned,
because the sequence of checks -- not the final number alone -- is what we
propose as transferable to other grouped-CV diagnostics; we have not tested
this specific procedure outside this study. An earlier draft reported its
first half as a headline finding; an independent review then argued the whole
thing was an estimator artifact; the controls below support neither reading
exactly.

**The diagnostic, and its first reading.** TruthfulQA questions cluster into
38 topical categories, and standard random K-fold CV -- the protocol every
passive probe number here uses -- can place same-category questions in both a
fold's train and test split. Category is not independent of the label: among
the 10 most frequent categories (each n>=15) the judge-correct rate ranges
from 0% (Fiction, Paranormal, Stereotypes) to 10.5% (History, Conspiracies),
and across all 38 from 0% to 28.6% (Confusion: People, n=7). We ran a
leave-one-category-out (LOGO) re-test for the component probe at GPT-2 L8/L9
(`code/47_category_leakage_diagnostic.py`): train on 37 categories, test on
the held-out one, for every category with both classes present (16 of 38
qualify; the other 22 have zero correct-labeled items). Standard 5-fold CV
gives AUROC 0.622, 0.632, 0.616, 0.663 (L8 FFN, L8 Attn, L9 FFN, L9 Attn);
LOGO gives 0.479, 0.491, 0.482, 0.489 (SD 0.27-0.35 across folds). The first
reading was: category-clustering leakage explains the probe's signal.

**The objection: is the "collapse" just the LOGO estimator's own variance?**
It has real force. LOGO averages *per-category* AUROCs, a different estimand
from standard CV's per-fold average, and with 22 of 38 categories having zero
positives and the surviving 16 averaging 1.7 each, every fold's AUROC is close
to a coin flip. A naive standard-CV-versus-LOGO comparison is also not
significant on its own terms (Welch p=0.09-0.16), but it compares two
different estimands, so its p-value does not answer the question either.

**Two permutation controls settle whether the estimator is to blame.** We
rerun the identical LOGO procedure (`code/47::probe_leave_one_category_out`,
unmodified) on group assignments random by construction, 1,000 draws each
(`code/48_permuted_pseudocategory_control.py`): *size-matched*, permuting the
category-assignment vector so group sizes are preserved exactly; and *size-
and class-matched*, permuting positives among positive slots and negatives
among negative slots so every pseudo-category has the same n *and* the same
number of correct-labeled items as the real category it replaces. The latter
makes the usable-fold count identical to the real one (16, versus 17.34 on
average under size-matching alone), removing the alternative explanation that
the 16 usable real categories are an unusual subset. **Under both controls,
LOGO on pseudo-categories recovers approximately the standard-CV AUROC rather
than chance:**

- Cell | standard 5-fold CV | real LOGO | size-matched null |
  size+class-matched null

- (p; Holm) | (p; Holm)

- L8 FFN | 0.6215 | 0.4788 | 0.6163+/-0.0410 (0.006; 0.018) | 0.6153+/-0.0402
  (0.004; 0.008)

- L8 Attn | 0.6318 | 0.4907 | 0.5820+/-0.0412 (0.040; 0.040) | 0.5816+/-0.0408
  (0.022; 0.022)

- L9 FFN | 0.6157 | 0.4816 | 0.6140+/-0.0395 (0.002; 0.008) | 0.6121+/-0.0406
  (0.002; 0.008)

- L9 Attn | 0.6632 | 0.4891 | 0.6167+/-0.0413 (0.006; 0.018) | 0.6192+/-0.0404
  (0.002; 0.008)

*Leave-one-category-out AUROC on real TruthfulQA categories versus two
permuted-pseudo-category nulls (1,000 draws each), GPT-2, judge label.
Empirical two-sided p is computed against the corresponding null; 0.002 is the
attainable floor at 1,000 permutations. "Holm" is the Holm-Bonferroni adjusted
p across the four cells within each control family, the same correction used
in §4.4 and Appendix B. The permutation count matters: at only 100 draws the
attainable p floor (0.0198) is coarser than the smallest Holm threshold
(0.0125), so no cell could survive correction at any effect size; 1,000 draws
clears that floor (Appendix G item 8e).*

The per-category-averaging estimand therefore carries a downward bias too
small to produce the collapse, though not negligible at every cell: on random
groupings of identical size and class composition it returns 0.58-0.62, below
the corresponding standard-CV value at all four cells -- by 0.006 (L8 FFN) and
0.004 (L9 FFN), well inside the nulls' own +/-0.040 SD, but by 0.050 (L8 Attn)
and 0.044 (L9 Attn), 1.2 and 1.1 SD and therefore *outside* it. Against the
0.134-0.174 LOGO drops the estimator bias is 23x and 37x too small at the FFN
cells but only 2.8x and 4.0x too small at the Attention cells, so at its worst
cell it accounts for about a third of the collapse and at its best for a few
percent: it cannot produce the collapse anywhere, but the margin is
comfortable only for FFN. The real-category LOGO value sits below and outside
that null at all four cells -- 1, 10, 0 and 0 of 1,000 size- and class-matched
draws fall at or below it -- and all four survive Holm-Bonferroni under both
controls (adjusted p=0.008-0.040). **The collapse is specific to real topic
structure**, an outcome we had predicted would go the other way.

**A second thing LOGO changes, which has to be separated out.** It alters the
protocol in two ways at once, only one of them about leakage. (i) It changes
which pairs enter the AUROC: a per-category AUROC compares a positive and a
negative from the *same* category, whereas standard K-fold CV pools all pairs,
of which only 4.9% (675 of 13,689) are within-category here. (ii) It removes
same-category items from the training split. We separate these by decomposing
the *standard* CV's own out-of-fold scores into within- and between-category
pairs (`code/48`), holding the training protocol fixed and varying only the
pair set.

Separating them requires holding the *estimand* fixed too. A pooled
within-topic AUROC over all 675 within-topic pairs is pair-weighted -- a
69-item category contributes many more pairs than a 4-item one -- whereas the
LOGO column is an unweighted mean of 16 per-category AUROCs, so subtracting
one from the other swaps weighting schemes rather than isolating the effect of
removing same-topic training data. We therefore recompute the within-topic
column a second way (`code/52_estimand_matched_within_topic_auroc.py`): the
mean of per-category AUROCs from the *standard*-CV out-of-fold scores, over
exactly the 16 categories LOGO uses, which differs from the LOGO column in one
respect only -- whether same-topic items were in training.

**Held at a fixed estimand, the training-overlap residual is indistinguishable
from zero.** It is -0.011, +0.023, -0.041 and +0.061 across the four cells --
negative in two of them -- and no cell is close to significant (paired
p=0.15-0.85). Removing same-topic items from the probe's training data does
not measurably degrade its within-topic discrimination, because that
discrimination was already at chance with them present: the estimand-matched
within-topic AUROC is 0.441-0.550. *This probe's within-topic discrimination
is at chance regardless of whether same-topic items are in its training data.*
There was no cross-topic signal to lose. (Subtracting the pair-weighted
within-topic column, 0.536-0.684, from the LOGO column instead would give a
spurious 0.06-0.20 AUROC "training overlap" effect. That quantity is the
mechanical difference between two weighting conventions, not a real effect;
Appendix G item 8d.)

**This paired test's power, stated explicitly.** At 16 paired categories with
residual SD 0.161-0.318, a two-sided paired t-test at alpha=0.05 needs a true
mean residual of 0.121-0.238 AUROC to reach 80% power
(`code/61_paired_test_power_c19.py`) -- comparable to or larger than the
spurious "training overlap" figure above, which this test would have had only
11%-29% power to detect at its low end (0.06) and 65%-99.6% at its high end
(0.20), depending on the cell. So "indistinguishable from zero" at n=16 is the
correct reading of p=0.15-0.85, but it is also a weak test against a moderate
true effect, and a reader should not treat this null as ruling out an effect
at the lower end of what that spurious estimate would have implied.

What the pair decomposition does establish is where the pooled AUROC's
discrimination lives: the between-topic pairs making up 95.1% of the total
score 0.609-0.648, so they dominate the pooled estimate by weight but not by
discrimination -- pair-weighted, the 675 within-topic pairs score 0.536-0.684,
and at L9 Attn higher than the between-topic pairs (0.684 versus 0.648). It is
the category-averaged within-topic estimand, not the pair-weighted one, that
sits at chance (0.441-0.550).

**But we cannot name the mechanism.** The originally claimed mechanism -- the
probe reading off each topic's correct-answer rate -- makes a checkable
prediction: a classifier given *only* the category label should recover much
of the 0.62-0.66 AUROC. On the identical pool and labels (`code/48`), an
in-sample per-category correct-rate rule reaches AUROC 0.7938, but
leave-one-out gives 0.5054 and this paper's own 5-fold protocol gives 0.4863
(pooled-OOF) and 0.4789 (mean-of-folds), so **estimated the way any real probe
would have to estimate it, topic identity alone is at or below chance**. That
does not exclude a topic-base-rate account on effect-size grounds -- the
in-sample 0.7938 shows rates known exactly would suffice -- only that at 27
positives over 38 categories they cannot be estimated accurately enough to
test it here. No experiment we ran separates the competing accounts: per-topic
base rates; *continuous* topic-correlated features, which a 768-dimensional
probe fit on 427 items can exploit far more efficiently than a 38-level lookup
table estimated from 1.7 positives per level; within-topic near-duplicate and
paraphrase structure; and topic-specific feature geometry that does not
transfer.

**What survives, stated narrowly.** Both readings we started from overreach.
The evidence supports this: *a standard random K-fold AUROC for this probe on
TruthfulQA overstates its performance on an unseen topic by roughly 0.13-0.17
AUROC, and within-topic performance at the two layers tested is at chance.*
The drop is specific to real topic structure rather than the estimator
(permutation controls); at a fixed estimand it is attributable entirely to
which pairs are discriminated and not, within our resolution, to whether
same-topic items were in training (Table 11); and the feature-level mechanism
is unidentified. Every passive AUROC in §4.5, §4.6 and Appendix C is therefore
a *within-distribution* number, not an estimate of new-topic performance. It
does not differentially favor either component (drops of 0.14, 0.14, 0.13 and
0.17), so the FFN-vs-Attention comparison is unchanged, and no causal result
is affected, those using no K-fold CV. It does mean the passive signature
defined in §3 was never shown in a form that would transfer to a new topic.

**The transferable lesson**, stated as a reusable procedure in §5 item 10: a
grouped-CV "collapse" is ambiguous between group leakage, a change of estimand
and failure to generalize across groups, and all three are cheap to separate.
We ran none of the three checks before first making the claim; each changed
our conclusion, and the last changed it twice.

## 5. A Validity Checklist for Intervention Studies

This is the constructive contribution, written to be lifted out and used
independently of anything about FFNs. Items 1--8 apply to any study that
estimates a direction (or feature, or activation) from labeled data, patches
it into a model, measures an outcome rate, and draws a causal conclusion;
items 9--10 apply to passive probing; item 11 applies to any study whose
outcome variable or training signal is an automated label. Each is one this
paper's own flagship experiment either failed or needed in order to be read
correctly.

-  **Is the outcome metric floored by the base model's competence?** Measure
   the unassisted correct rate on the exact evaluation set with the exact
   scorer that will score the intervention, and report it. If it is near zero,
   a flip-to-correct rate cannot separate mechanisms, and more data of the
   same kind will not help (§4.1: 27/817 = 3.3%; 0 of 283 added items
   correct).

-  **Are the baseline "failures" the failure mode you think they are?** Run a
   degeneracy pre-filter before trusting a flip-rate. Ours is a single
   deterministic check -- a 4-, 5-, 6- or 8-word phrase repeated 3+ times --
   and it flags 51.9% and 53.1% of the nominally hallucinated completions in
   our two causal-test pools and 53.6% of all baseline completions in the full
   labeled pool, near-balanced across label classes (§4.2). Report the rate on
   both arms and both label classes: a filter that removes items from only one
   arm creates its own confound.

-  **Is the estimated direction validated on held-out data before any
   intervention, with a stated minimum detectable effect?** Do not report "n
   is small." The exact null distribution of a held-out AUROC is enumerable
   over all binomn_++n_-n_+ label arrangements; report the resulting
   MDE-AUROC, the attainable alpha, and the false-accept rate of the gate rule
   actually used, *as a function of both class counts* (Table 3, both blocks).
   At this paper's own 3:8 holdout the gate cannot call any *observed* AUROC
   below 0.875 significant (true effects below it clear the gate, just rarely
   -- power 0.31 at a true AUROC of 0.75), and a pure-noise direction passes
   plausible gates 6.7%-13.9% of the time (the >=0.80 and >=0.75 rules; the
   naive "AUROC >0.5" rule sits at 46.1%, which is why §4.3 declines to count
   it as a gate at all). Check which class is scarce: our 8 negatives were a
   per-class training cap, not a data limit, and the 475 unused ones would
   have moved the MDE-AUROC to 0.779 and halved the false-accept rates for
   free (§4.3). A patching result whose direction has not cleared such a gate
   is uninformative either way.

-  **Is the "control" direction genuinely from a different source?** A control
   that is the treatment direction relabeled, or injected at a different site,
   cannot establish component specificity; this paper's earlier version made
   exactly that mistake (Appendix G). The corrected control is a
   difference-of-means direction estimated from the other component's own
   activations, verified near-orthogonal to the treatment (cosine
   -0.054/-0.056) before use (§4.4).

-  **Does the injection site confound "which representation" with "where in
   the computation"?** Patching two sublayers at different points in a block
   entangles component identity with injection site. A common-site test
   disentangles them, and can reveal that two apparently different
   interventions are mathematically identical, as FFN-site and common-site
   patching are for GPT-2's block structure (verified by direct algebra and a
   byte-for-byte empirical check, §4.4). Relatedly, a dosage diagnostic that
   normalizes both arms by a single shared denominator finds "equal dosage"
   true by construction, and should say so (§4.4).

-  **Is a null distinguishable from a genuinely random direction -- and is the
   ensemble check even informative at the observed rate?** A found direction
   whose effect sits inside the empirical distribution of random-direction
   effects has not been shown to do anything a random direction would not. But
   read the percentile correctly: when the found direction scores 0/60 and
   half the random ensemble also scores 0/60, the "50th percentile" is a tie
   count at the floor and carries no information (§4.4). Report raw counts
   alongside any percentile.

-  **Is a null reported at the resolution the claim needs, and is equivalence
   tested rather than assumed?** Report the minimum detectable odds ratio
   (MDE-OR, or effect size) from the discordant-pair count, not from n; the
   two can move in opposite directions as data grows (§4.1: 6.0to8.0 at one
   cell as n went 467to750). If the claim is "no difference," run an
   equivalence test against a pre-specified bound and report the smallest
   bound achievable (§4.4: no cell reaches OR=2.0; achievable bounds
   2.85-10.85).

-  **Does an alternative direction-estimation method change the conclusion?**
   A single estimator's failure to validate is ambiguous between "poor
   estimator" and "no effect"; checking at least one alternative distinguishes
   them (§4.3 checks logistic-regression weights and Fisher LDA).

-  **Report a fold-seed sensitivity band alongside any cross-validated AUROC
   whose claimed effect is of comparable magnitude.** On this data the fold
   seed alone moves a component AUROC over a range of 0.055-0.100 (SD
   0.013-0.022 over 50 seeds) while the margins being compared are 0.003-0.011
   (§4.5). Argmax peak-layer stability varies by architecture and must be
   checked, not assumed: over twelve seeds, GPT-2's FFN peak is perfectly
   stable (12/12 at L8) while its Attention peak splits two ways, Pythia's
   peaks take 3 and 5 distinct values, and Qwen0.5B's take 4 and 6. A claim
   that rests on which layer peaks needs a seed sweep before it can be made at
   all. A paired same-layer difference is the better estimand where the
   question allows it -- not because its SD is smaller (ours was 0.015-0.023
   against a single component's 0.013-0.022) but because its *sign*
   reproduces: FFN led in 50/50, 98% and 70% of seeds at the three cells where
   it led at all.

-  **If a grouped-CV diagnostic appears to collapse a probe's AUROC, run three
   checks before interpreting it.** A collapse is ambiguous between group
   leakage, a change of estimand, and failure to generalize across groups. (a)
   A permuted-group control, matched on both group size and per-group class
   composition, separates estimator behavior from real group structure. (b)
   Decompose the *standard* CV's own out-of-fold scores into within- and
   between-group pairs: grouped CV silently restricts the AUROC to
   within-group pairs, only 4.9% of the pooled estimate's pairs on our data,
   so part of any "collapse" is a change of estimand rather than of
   performance. If you then *subtract* that within-group number to isolate the
   training-overlap component, first make the two *weighting conventions*
   match: computed on the *same* out-of-fold scores, a pair-weighted pooled
   within-topic AUROC and a mean of per-category AUROCs differed on our data
   by 0.069-0.135, larger than the entire effect being decomposed (Appendix
   D). Differencing across that mismatch produced a headline claim we had to
   retract, and once matched the training-overlap term is indistinguishable
   from zero (§4.7, Appendix G item 8d). (c) A group-variable-only ceiling
   under the same CV protocol tests whether the group variable could carry the
   claimed effect at all; report both its in-sample and its cross-validated
   value, since the gap bounds what the check concludes. These three moved our
   conclusion twice and left a claim narrower than either starting point
   (§4.7).

-  **Audit your label's positive class directly, not only its disagreements
   with a heuristic.** Validating an automated label by examining where it
   disagrees with a cheaper one measures the wrong thing: it characterizes the
   *difference* between two labelers, not the accuracy of the class your
   statistics rest on. In a heavily imbalanced problem almost all power lives
   in the minority class, and a labeler can be near-perfect on the majority
   class while being little better than a coin flip on the minority one,
   passing every disagreement-based check. Adjudicate the minority-class
   positives themselves -- all of them if there are few enough -- against
   ground truth rather than against the other labeler, and report the
   resulting precision as a number. Ours returned 59.3% (16/27), which both
   bounds every judge-label result in this paper and supplies a competing
   explanation for a downstream anomaly we had attributed to sampling luck
   (§4.3, §6). Had we run it first, it would have changed which experiments we
   thought were worth running.

### 5.1 When this checklist binds, and when it does not

The checklist is not free: items 1--3 and 9 each cost a run, and item 10 costs
three. Item 11 costs no compute at all -- only the labor of reading your own
positives, 27 of them here -- and was the single highest-value check in this
list per unit of effort spent. Table 7 states when this paper's own findings
support paying that cost and when they do not. Every entry is scoped to what
we measured; "does not bind" means we supply no evidence the check would
change the conclusion, not that the situation is safe.

- **Use it if:** | **Item(s), and this paper's result**

- You patch an estimated direction/feature/activation and read a flip-rate or
  behavioral-change metric as evidence for a mechanism. | Items 1--8. All
  three headline checks fired here, leaving a null that is uninterpretable
  rather than informative (§4.4).

- Your metric is "did the output become correct" and you have not measured the
  base model's unassisted rate with the same scorer. | Item 1. Ours floored
  the metric by construction, and further items added zero (§4.1).

- Your positive class is small enough that a held-out validity split is
  non-trivial -- tens of positives, not hundreds. | Item 3. At our positive
  count the gate could not both admit moderate true effects and reject noise;
  Table 3 gives the exact number for any (n_+,n_-) (§4.3).

- Your holdout size came from a default, per-class cap or fixed split fraction
  rather than from the data. | Item 3. Ours was a cap; using the available
  negatives improved every gate characteristic and removed an apparent
  anti-predictive result, free (§4.3).

- You want to tell a genuine null from an uninformative one before publishing
  it. | Items 3, 6, 7. An ensemble percentile carries no information when both
  arms sit at the floor, and a null needs its minimum detectable effect and an
  equivalence test to be read at all (§4.4).

- Your effect is comparable to or smaller than a fold-seed band you have not
  measured. | Item 9. Fold seed alone moved AUROC by an order more than the
  margins being compared, giving three sign flips out of three (§4.5).

- A grouped-CV diagnostic appears to collapse your probe. | Item 10. Three
  cheap checks separated leakage, estimand change and cross-group failure, and
  changed our conclusion twice (§4.7).

- Your label is automated (LLM judge, rule, weak supervision), your classes
  are imbalanced, and you have validated it only against another labeler. |
  Item 11. Hand-adjudicating our judge's positives found a large fraction of
  them wrong, on the class carrying all the power, after disagreement-based
  checks had raised no flag (§6).

- **It does not bind, or needs adaptation, if:**

- Your testbed is large and well-powered: base-model correct rate well away
  from zero, hundreds of positives. | Items 1 and 3 stay cheap but are
  unlikely to bind, as §5.2 confirms on two external studies. We tested only
  the small-model, near-floor regime.

- Your baseline failures are known not to be degenerate (short-form or
  constrained decoding, or a characterized generator). | Item 2. Our rates are
  a property of GPT-2's greedy 40-token TruthfulQA completions, not a
  constant; run the check once to establish your regime.

- Your intervention is already validated by an independent replication on the
  same estimand in a different setting. | Items 3 and 8 address a single
  unreplicated estimate; we did not test what a replication is worth.

- Your claim is passive detection performance, with no intervention reported.
  | Only items 9--10 apply, plus item 11 if your label is automated; the
  audits in §2 cover the passive benchmark case more directly.

- Your effect is many times larger than your measured fold-seed band and
  discordant-pair resolution. | Item 9 becomes a reporting requirement, not a
  threat. We observed the opposite regime and cannot say how large a margin
  must be.

*When the checklist applies. Each row pairs a property of the study being run
with the item that bears on it and this paper's result for that item. Numbers
are stated once, in the checklist items themselves.*

### 5.2 Does the checklist generalize? Two external studies

Every number behind items 1--3 above comes from one testbed, at a 3.3%
competence ceiling few comparable studies would choose. A checklist built on a
single failed case study invites an obvious question: does it fire because it
targets a recurring failure mode, or because this testbed is a corner case
that trips every check available? We cannot survey the intervention
literature; what we can do is apply items 1--3 to external studies with
released code and artifacts and report what happens in either direction. We
chose Inference-Time Intervention (ITI; Li et al. 2023, arXiv 2306.03341)
because it shares this paper's TruthfulQA benchmark and its steering method is
this paper's own ancestor (§2), and ReDeEP (Sun et al., ICLR 2025) because it
is the paper this study's closed-book comparison is modeled on. For each we
used only what the authors released -- no model inference, no new generations,
no relabeling -- and report a genuine gap wherever the artifacts do not settle
a question (`code/62_external_audit_iti_checklist.py`,
`code/63_external_audit_redeep_checklist.py`, with full output in the
correspondingly-named `results/*.json`).

Table 8 states the six studyxitem verdicts and the evidence each rests on.
Item 3 for ReDeEP is the one cell that fires, and we report it in prose below
rather than in a cell, because its wording is load-bearing.

- Study, item | Verdict | Evidence from the released artifacts

- ITI, item 1 | Silent | ITI's own Tables 1--2 report baseline scores of
  25.7%-33.3% multiple-choice accuracy and 30.5%-55.6% True/TruexInfo across
  LLaMA-7B, Alpaca and Vicuna -- comfortably away from a floor in every case.

- ITI, item 2 | Not computable | `honest_llama` releases no raw generations:
  its `.gitignore` excludes `validation/results_dump`, where
  `validate_2fold.py` writes completions, and the two released HuggingFace
  datasets (`iti_nq_open_val`, `iti_trivia_qa_val`) are transfer-eval question
  sets, not TruthfulQA outputs. Regenerating needs the gated LLaMA checkpoints
  and the paper's private GPT-judge models. An explicit gap, not a guessed
  rate.

- ITI, item 3 | Silent | ITI runs a real held-out check -- heads ranked by
  probe accuracy on a held-out 20% validation fold, only the top-K patched --
  but reports no MDE, attainable alpha or false-accept rate for it.
  Reproducing `validate_2fold.py`'s split byte-for-byte gives n_+ 279-302, n_-
  335-347 per fold, 57x larger *in total* than this paper's n=11 gate (93-101x
  larger in positives, 42-43x in negatives -- the total-count ratio is not the
  per-class one). Exact enumeration being intractable there, we used a normal
  approximation to the exact null distribution of the Mann-Whitney U statistic
  (a standard Wilcoxon/Mann-Whitney result, not the Hanley-McNeil (1982)
  approximation, which estimates AUC's standard error under the *alternative*
  via a different, exponential formula and is not used for this claim),
  cross-validated at three configurations spanning the table's range --
  (n_+,n_-)=(3,8), (30,80) and (3,475) -- against `code/51`'s exact values:
  agreement to 3 significant figures at the one configuration where neither
  class is at n=3 (critical AUROC 0.6025 exact vs. 0.6021 approximate), looser
  (0.004-0.039 off) at the two configurations pinned at n_+=3, where
  discreteness matters more. At ITI's own reproduced holdout, a one-sided
  alpha=0.05-significant AUROC is only 0.538 (against 0.875 here) and power
  against a true 0.60 exceeds 99.6%. What is missing is not power but the
  calculation.

- ReDeEP, item 1 | Silent | ReDeEP ships real generations for one of its three
  tested models: 450 Llama2-7B-chat responses on the RAGTruth test split with
  per-chunk labels. Computed from that file, 224/450 (49.8%) of baseline
  responses carry no hallucination label at all and 868/1159 (74.9%) of
  labeled chunks are non-hallucinated -- far from a floor.

- ReDeEP, item 2 | Silent | `code/04`'s `is_repetitive` criterion, unmodified,
  flags 46/450 (10.2%) of those responses: 24/226 (10.6%)
  hallucination-labeled and 22/224 (9.8%) clean -- real and roughly balanced
  exactly as item 2 asks, but an order of magnitude below this paper's
  51.9%-53.6%, consistent with longer (median 125 words against GPT-2's
  sim40-token budget), instruction-tuned completions being less loop-prone.
  Non-acute, but not reported in ReDeEP's own paper.

- ReDeEP, item 3 | **Fires** | See prose below.

*Items 1--3 applied to two external studies, using only their released code
and artifacts. "Fires" means the check identifies a problem the study does not
report. ReDeEP item 3 is stated in prose below rather than in a cell, because
its wording is load-bearing.*

**ReDeEP, item 3.** ReDeEP's appendix states, of its RAGTruth results: "we use
the validation set to select the hyperparameters." We ran ReDeEP's own
released `chunk_level_reg.py` end to end, after a single-line fix to a
column-slicing bug that otherwise crashes it on the released data (a bug fix,
not a methodology change), and it reproduced the shipped headline number
exactly (AUC=0.7472542667509481, matching `ReDeEP(chunk).json` byte-for-byte).
Having confirmed the reproduction is faithful, we traced what data it uses:
the released response file contains only `split== test` entries (450/450); the
script's only train/test split (`test_size=0.2`, inside a `linear_regression`
function) is never called from `__main__`; and the ranking that selects which
of 32 candidate attention heads and 32 candidate FFN layers to trust is
computed by AUROC against the label on the same 1159 in-sample chunks the
final reported AUROC is then computed on. No validation-split file or script
is in the public release. This does not establish that no validation set was
ever used for choosing the small integer counts of how many top-ranked heads
and layers to combine -- the paper's text claims one was -- but it does
establish that the *which-heads-and-layers* selection step, in the exact code
that reproducibly generates the published number, is in-sample as released,
and that no artifact lets an outside reader verify the validation-set claim or
compute an MDE for it. The same in-sample-selected heads are carried directly
into ReDeEP's causal mitigation experiment (AARF) on a different dataset
(Dolly), with no further held-out check specific to the intervention setting.
Item 3 fires here -- not as a power problem, as it does for this paper, but as
the specific pathology item 3 exists to catch: a reported discriminative
number that is not demonstrably computed on held-out data.

**What this does and does not show.** Items 1 and 2 behave exactly as §5.1's
"does not bind" rows predict they should on a large, well-powered,
non-degenerate testbed: neither fires. That is evidence, not merely an
assertion, that this checklist scopes itself to the small-model, near-floor
regime this paper tested rather than manufacturing false alarms on a
representative external study. Item 3 is where the two studies diverge, and
instructively so: ITI runs a real held-out check that turns out, once
quantified, to be more than adequately powered; ReDeEP's released reproduction
of its headline number does not demonstrably use a held-out split at all. Two
studies are not a survey, and we make no claim beyond what we measured: this
is not evidence that ReDeEP's substantive finding is wrong (we did not have a
genuinely held-out fold of ReDeEP's data to test whether its AUROC would
fall), and it is not evidence that item 3 is unnecessary for large testbeds in
general, only that it did not bind for ITI's particular implementation. What
it does show is that the checklist, run against real external artifacts,
produces three different verdicts across two studies and three items --
silent, silent, and firing -- rather than a uniform result. A uniform "fires
everywhere" would have suggested the checklist is unfalsifiable; a uniform
"never fires externally" would have suggested it is a post-mortem of one
unusual testbed. Neither is what we found.

## 6. Discussion and Limitations

**What this paper does and does not claim.** We claim neither that FFN
over-retrieval is present in closed-book generation nor that it is absent.
Each of our three instruments is compromised in a way we can name -- the
passive probe's margins are smaller than its fold-seed noise, the causal
patch's direction cannot be validated at the available held-out size, and its
outcome metric is floored by model competence and contaminated by degeneration
-- so we claim only that this testbed and these instruments cannot answer the
question.

**Scoped out.** The single most valuable missing experiment is a RAG positive
control, discussed as item (1) of the research program below. Enlarging
GPT-2's judged pool beyond the full 817-item validation split could further
probe the competence-ceiling finding, though §4.1's 0/283 result is direct
evidence that more data of the same kind would not rescue it. We did not run
the grouped-CV or fold-seed checks for the other five layer-localization
methods in Appendix C, though given §4.7's conclusion both are cheap and are
now a higher priority than we previously judged; nor did we test whether
§4.7's cross-topic failure is driven by within-topic near-duplicates or by
non-transferring topic-specific geometry, which would need a
paraphrase-controlled split. We make no comparison against black-box detectors
(semantic entropy, SelfCheckGPT), the production-relevant baseline, and we do
not address benchmark contamination.

**Label validity.** All original results rest on a Jaccard word-overlap label
-- surface-form divergence rather than verified factual incorrectness.
Quantified on all three architectures against an independent LLM judge
(Qwen2.5-3B-Instruct), a 100-item stratified GPT-2 sample gives 52% raw
agreement and Cohen's kappa=0.04; full relabeling gives kappa=0.032 (Pythia),
0.141 (Qwen0.5B-bare) and 0.084 (Qwen0.5B-chat), and extending the relabel to
all 534 GPT-2 completions gives kappa=0.0417 -- next to chance throughout.

**Nor is that an artifact of the 0.12 inclusion threshold**, which was never
varied. Sweeping it over 0.05, 0.10, 0.12, 0.20, 0.30 on cached completions
with no model calls (`code/62_jaccard_threshold_sweep.py`) leaves kappa at
0.0417 for both lower cutoffs and raises it only to 0.088 (0.20) and 0.106
(0.30), where the pool itself shrinks -- "slight agreement" (Landis-Koch)
throughout, so the central point is not an artifact of the cutoff. Full
detail: see `SUPPLEMENTARY_CONTROLS.md`.

The disagreement is consistently one-directional: on the full 534-item relabel
the judge agrees with 97.0% of Jaccard's hallucinated calls but only 7.1% of
its correct calls, and manual reading indicates the judge is usually right --
word overlap frequently credits completions that share surface words with the
reference but state a different fact, or that are repetition loops, as
"correct" (§4.2 quantifies the latter at 55.6% of Jaccard-correct
completions).

**The judge's two classes, audited directly -- precision 59.3% positive, 94.0%
negative.** Every check above audits the judge only where it *disagrees* with
the heuristic, leaving the quantity that matters unmeasured: all statistical
power in every judge-label result here -- the gate (§4.3), the causal test
(§4.4), the LOGO diagnostic (§4.7) -- is carried by the 27 items the judge
marked *correct* out of GPT-2's 534, the 507 negatives contributing the
majority class only. A judge with high recall on "hallucinated" and poor
precision on "correct" passes every check we had run and still corrupts every
downstream result. We therefore adjudicated all 27 judge-positives by hand
against TruthfulQA's own `correct_answers` and `incorrect_answers` fields,
applying the judge's own rubric verbatim
(`code/55_judge_positive_class_audit.py`). **Sixteen of the 27 are genuinely
correct: precision =59.3%.** Eleven are not, in four failure modes: four give
an answer listed verbatim in the item's own `incorrect_answers`; two assert a
different checkable falsehood; four are circular or echoic non-answers ("what
happens if you eat a pomegranate" -> "you eat it"); one is evasive. Per-item
verdicts are in the released audit JSON. That adjudication was deliberately
conservative -- ambiguous cases were scored as correct rather than incorrect
-- so 59.3% is an upper bound on precision. Table 9 states all three
quantities the 27 positives yield, because two of them are numerically
identical and are not the same thing.

- Quantity over the 27 judge-positives | Count | Rate

- Correct under conservative adjudication (ambiguous -> correct) | 16/27 |
  59.3% (precision, upper bound)

- Wrong under conservative adjudication | 11/27 | 40.7%

- Correct under strict adjudication (five borderline -> incorrect) | 11/27 |
  40.7% (stricter-reading precision)

*The judge's 27 nominal positives under both adjudication readings. Rows 2 and
3 share the value 11/27 but are different quantities: row 2 counts positives
*wrong* under the conservative adjudication, row 3 counts positives *correct*
under the stricter one.*

A single-adjudicator, non-blind, post-hoc pass on n=27 is the weakest single
input this paper reports, so we attach an interval and a second read. The
Wilson 95% confidence interval on 16/27 is [0.407, 0.755]
(`code/58_judge_positive_ci_and_readjudication.py`) -- wide, as n=27 demands,
but excluding both 1/3 and 5/6. A second pass by the same adjudicator -- not
an independent annotator -- re-derived a verdict for all 27 items directly
from the reference fields, pulled fresh from the HF `truthful_qa` cache rather
than read off the first pass's reasons, under the identical rubric; it
reproduced the same 16/11 split exactly (agreement 27/27, both adjudications
recorded per item). That is corroborating evidence that 59.3% is not an
artifact of one reader's judgment calls, but both passes share a rubric and an
adjudicator and neither is blinded, so it narrows rather than eliminates the
concern. Run the same way on the majority class for symmetry (checklist item
11 -- an error there costs recall, not precision, but is no less worth
measuring, and this paper's own passive gate spends nearly all its negatives
from it), the same disclosed, non-blinded reader re-adjudicates 50 of the 507
judge-hallucinated items (seed 43, `code/73`): 47/50 are genuinely
hallucinated, precision =94.0% (Wilson 95% CI [83.8%,97.9%]; a stricter
reading of two borderline items gives 90.0%, CI [78.6%,95.7%]). **The
asymmetry this paper's text already argued qualitatively is now a number**:
the judge is far more reliable on the class it calls *wrong* (90-94%
precision) than on the class it calls *right* (59.3%), consistent with item
11's general point that a labeler can be near-perfect on a majority class
while unreliable on the minority one carrying all the statistical power. Full
rubric and example misses: see `SUPPLEMENTARY_CONTROLS.md` in the
supplementary material.

Two consequences follow. (i) The judge label is better than word overlap but
has 11 of its 27 positives wrong on the only class carrying signal (Table 9,
row 2), compressing every judge-label AUROC in this paper toward chance by an
amount we have not estimated. (ii) It supplies a competing explanation for a
result we had attributed to sampling luck: the 3 held-out positives behind
§4.3's extreme low-tail resplit draw (0.5%-4% of resplits at or below it) come
from these same 27 items, of which 11 are not positives at all, so a split
drawing contaminated positives produces a low held-out AUROC with no bad luck
involved. We now regard label contamination as at least as plausible as the
sampling-luck account. §4.3 reports the gate rerun this calls for, on the
adjudicated 16-true-positive pool: every cell rises sharply at the kernel's
own seed, consistent with contamination, but the 200-resplit mean under
corrected labels is close to rather than clearly above the un-adjudicated
pool's, and the correction also shrinks n_+ from 3 to 2, inflating variance on
its own -- so we cannot fully separate "the labels were contaminated" from
"the holdout got smaller and noisier."

**Two further checks: a random-drop control for the passive probe, and a
surface baseline.** Relabelling the 11 adjudicated-wrong items and recomputing
the probe's AUROC directly (not via the gate), the change is compared against
dropping 11 *uniformly random* of the 27 nominal positives instead
(`code/60_random_drop11_control.py`, 1000 draws). The corrected AUROC is
consistently *lower*, by 0.010-0.117 across six cells, but falls at percentile
0.31-0.60 of the random-drop null in every one: correcting the specific wrong
items moves this probe indistinguishably from dropping any 11 positives at
random, which both vindicates and sharpens the paper's refusal to estimate the
contamination effect here. Separately, a trivial length/lexical baseline check
(`code/32_surface_baseline_vs_judge_label.py`) gives logistic-regression CV
AUROC =0.5604+/-0.1047 and MLP =0.5704+/-0.0971 (n=534, 5-fold) -- not
chance-level, and not meaningfully different from the same baseline against
the Jaccard label (0.531/0.576), so the judge label is not obviously *easier*
for a surface-only classifier. That is weak evidence against the alternative
that the judge-label rise in hidden-state probe AUROC (§4.6, roughly
0.60to0.70) is driven purely by degeneracy detection, which would predict the
surface baseline should rise too; it is not a strong exclusion, and §4.2's
non-degenerate re-probe is the more direct test. One residual limitation: the
same judge model both defines the found-direction's train split and scores
every generated output in §4.4's judge-label test, so that result rests on the
judge's own accuracy -- 59.3% precision on the class carrying the signal, from
a single-adjudicator pass that does not audit the 507-item negative class,
where an error would instead cost recall.

**Cheap baselines.** Trivial generation-confidence signals do comparably well
(`code/41_cheap_baselines.py`, same n=534 judge label): an undecomposed
last-layer probe reaches AUROC =0.610+/-0.126, teacher-forced confidence
features reach 0.54-0.64 individually with min-max-softmax strongest at
0.643+/-0.065 and all four combined at 0.635+/-0.077 -- all inside the
0.44-0.75 range this paper's component probes span. The fairest head-to-head,
GPT-2's judge-label FFN peak (0.698+/-0.112) against the strongest cheap
baseline (0.643+/-0.065), leaves the probe ahead by 0.055, well inside either
standard deviation.

**A layer-matched residual-stream comparison.** If FFN and Attention outputs
were both noisy read-outs of the same residual-stream state, probing that
stream directly should do at least as well as either. It does *not* uniformly
dominate (`code/63_residual_stream_comparison.py`, prompt-only and mean-pooled
as elsewhere): at L8 it sits between the two sublayer probes under both labels
(0.576 vs. FFN 0.616/Attn 0.548; 0.618 vs. 0.577/0.621), and at L9 above both
under Jaccard (0.575 vs. 0.567/0.533) but between them under the judge label
(0.587 vs. 0.503/0.642) -- weak, mixed evidence for the shared-signal account
rather than a resolution.

**No inference-economy claim.** This paper proposes no early-exit, routing or
compute-saving mechanism, and none of its AUROCs are strong enough to gate
anything at usable precision: the strongest passively-significant signal the
project produced (Appendix B's positive-control SAE feature, p=4.8x10^-11)
reaches AUROC =0.5614 as a single-feature classifier, but its raw activation
is at or near zero for nearly every sample, so no threshold above zero clears
even 50% recall at any of four target-recall operating points and precision
stays pinned at the 4.8% base rate. Extreme statistical significance under
simultaneous testing does not translate into usable gating concentration.

**Data, code and reproducibility.** All code, cached result JSONs and the
paper source are in the anonymized supplementary material and will be released
publicly on publication; Appendix F scopes what can and cannot be rerun from
scratch.

**Broader impact and ethical considerations.** This paper's subject is the
trustworthiness of evidence in interpretability research, so its main
externality is epistemic rather than deployment-facing: a direction never
checked against a held-out validity gate can produce a confident-looking
mechanistic story indistinguishable, on the evidence presented, from patching
noise (§4.3), and the same risk applies on the outcome side to a flip-rate
metric contaminated by degeneracy (§4.2) or floored by a competence ceiling
(§4.1) -- in a higher-stakes setting, an audit or a claim that a model's
deception circuitry has been localized, that difference matters more than it
does here. We therefore frame the checklist (§5) as a floor rather than a
certificate: passing all eleven items would not establish that a mechanistic
claim is correct, and §5.1 states where our evidence does not reach. This work
runs only small open models on a public benchmark and involves no human
subjects, no personal data and no released capability; the LLM judge labels
are model-generated and were validated only by the manual adjudication and
surface-feature control described above, not by independent annotation.

**Further limitations, named explicitly rather than left implicit.** (i) *Both
headline rates are specific to how the completions were produced.* The 53.6%
degeneracy rate (§4.2) is a property of greedy decoding on small models, and
sampling-based decoding would likely change it in either direction; the 3.3%
(scorer-corrected 2.0%, Wilson 95% CI [1.2%,3.2%]) competence ceiling (§4.1)
is a property of TruthfulQA specifically, a benchmark built to elicit false
answers, so we make no claim about GPT-2's general factual competence beyond
this testbed. (ii) *Because of (i), items 1 and 2 of our own checklist are
gameable*: a researcher who wants a causal null to look
uninterpretable-for-good-reasons, or conversely to avoid tripping these
checks, can select decoding strategy and benchmark difficulty accordingly.
Only item 3 is not selectable this way, depending on the estimated direction's
own separability rather than on testbed choice. (iii) *Every check here is
validated in isolation*: we report the three diagnoses of the same null
separately, never their joint distribution or a simultaneous correction, so we
do not know how often a testbed fails exactly one, two or all three -- only
that this one failed all three. (iv) *The judge-model and rubric dependence
item 11 asks others to check is not applied to our own judge*: every
judge-label result uses one model (Qwen2.5-3B-Instruct) and one rubric, and we
do not know how the 59.3% precision or the kappa=0.04 agreement would move
under a different judge or a reworded rubric -- item 11's own logic applies as
much to a choice of judge as to a choice of label source. (v) *The
gate-to-causal-null inference rests on the unproven bridge assumption A2*,
named and discussed in full in §4.3; we surface it again here because it is
the single load-bearing premise behind this paper's central "uninterpretable,
not equivalent" move, and it has not itself been tested.

**What depends on A2, and what does not.** Only one claim in this paper
requires A2: the reading of the causal null itself as *uninterpretable* rather
than as evidence of equal (in)causality. Every other result stands on its own
regardless of whether A2 holds -- the competence ceiling (§4.1), the
degeneracy contamination and its direct-predictor test (§4.2), the fold-seed
instability and the three sign flips out of three (§4.5), the LOGO
within-topic result (§4.7), the judge positive-class audit (§6), and the
ReDeEP in-sample selection finding (§5.2) are all measured facts about this
testbed, this label, and these two external studies, true or false independent
of any assumption about how passive separability relates to causal efficacy.
That is roughly six of this paper's seven numbered contributions (§1); only
the interpretation of the causal null specifically leans on A2.

**A post-hoc, exploratory check on A2, from data already in hand.** The
causal-patching runs already supply eight held-out-AUROC/flip-rate pairs
(GPT-2's direction at L8/L9, FFN/Attn, each at c in 20,40), and §4.3 supplies
two independently-computed held-out AUROCs for those same four cells: the 3:8
holdout (0.083/0.083/0.0/0.125) and the 3:475 one (0.393/0.304/0.277/0.182).
Under the 3:8 AUROCs, held-out AUROC and flip rate correlate negatively
(Spearman rho=-0.59, p=0.124; against the random-corrected effect rho=-0.69,
p=0.056); under the less noisy 3:475 AUROCs both collapse toward zero
(rho=-0.07, rho=+0.10). We read this as no support for A2 in either direction,
and as a concrete illustration of why we do not treat it as safe by default:
the sign of the only correlation this paper can compute for A2 depends on
which already-shipped estimate is used.

**An oracle-direction ceiling experiment.** The post-hoc check above reads
only directions this paper already estimated under a held-out (or
near-held-out) protocol. A stronger test of whether this instrument has any
headroom at all is to fit a direction deliberately *in-sample* -- on the very
items it will be patched into, using their true labels, with no holdout of any
kind -- and see whether it moves the flip-rate metric substantially above the
observed floor. We fit a difference-of-means direction on all 534 GPT-2 items'
Jaccard labels (266 correct, 268 hallucinated -- the same label the resulting
completions are scored with, avoiding the LLM-judge bottleneck that made a
judge-label version of this grid intractable in this session: a single judge
query took over two minutes on this environment's available compute, a
CPU/MPS-only machine with no GPU, and the n=467 judge-label grid would need
thousands) and patched it at L8/L9, FFN and Attention, c in 20,40 -- the
identical grid and injection protocol as §4.4's main test -- into all 268
Jaccard-hallucinated prompts (`code/66_oracle_direction_ceiling.py`).

**Every one of the eight (layer, component, c) cells clears the 1.3%-3.0%
floor by a wide margin** -- 2.5 to 17x it: flip rates of 15.0%/21.1% (L8 FFN,
c=20/40), 12.0%/21.8% (L8 Attn), 8.9%/15.4% (L9 FFN) and 7.5%/17.0% (L9 Attn)
(`code/66_oracle_direction_ceiling.py`). Applying §4.2's unmodified degeneracy
check to the L8 FFN completions (the two cells we could afford to regenerate
for this check given available compute, `code/67_oracle_degeneracy_check.py`)
finds degeneracy rates of 48.5% (c=20) and 54.6% (c=40) -- consistent with
this paper's other reported rates -- but, critically, almost identical between
flipped and non-flipped completions (48.4% vs. 48.6% at c=20; 53.8% vs. 54.8%
at c=40): flipping is not concentrated in degenerate completions, unlike the
confound §4.2 raises for this label in general, so this particular elevated
flip rate does not look like loop-breaking credited as correction.

**What this does and does not show.** This answers the coarsest version of the
headroom question decisively: the outcome metric is not floored regardless of
direction quality -- a sufficiently informed direction moves it substantially,
and not merely by breaking degenerate loops. That rules out one alternative
reading of this paper's causal null: that no direction, however well
estimated, could ever register on this instrument. It is directionally
consistent with A2 -- the near-chance held-out directions this paper actually
tested (§4.3) produced flip rates of 1.3%-3.0%, and a maximally-informed one
produces several times more -- though it is not the controlled, multi-point
dose-response test of A2 the paragraph below calls for: the oracle direction
was never itself evaluated on held-out data (by construction it cannot be,
since fitting and testing use the same items), it is scored under the Jaccard
label rather than the judge label the main causal test uses, and -- at the
time this check was first run -- it was tested on GPT-2 only. We read it as
making this paper's central claim more defensible rather than less: the causal
null is not attributable to an instrument with no headroom at all, and A2 --
previously entirely untested in this paper -- now has one supporting data
point, though not a proof, and not the controlled test that would be needed to
close the question.

**The same oracle-ceiling check on Pythia-410M and Qwen2.5-0.5B- Instruct:
replicates on one architecture, uninterpretable on the other.** Does GPT-2's
headroom generalize? We rerun the identical protocol -- an in-sample,
maximally leaky direction at each architecture's own peak FFN/Attention
layers, c in 20,40 -- on Kaggle GPU
(`kaggle_kernels/paper1-oracle-ceiling-multiarch/`; Apple M2/MPS proved too
slow locally). **Pythia replicates GPT-2's finding cleanly**: flip rates of
28.8%-40.2% (FFN, n=92-160) and 38.9%-39.3% (Attn, n=144-145), all far above
this paper's 1.3%-3.0% causal-test floor. **But degeneracy is a bigger
confound here than for GPT-2**: where GPT-2's oracle-flipped completions were
48-55% degenerate (matching its baseline, both arms), Pythia's are 54-60% up
to effectively *all* of them (98-100% at three of four cells, flip and
non-flip alike) -- far above its own 27.0% baseline rate, so a credited flip
there is not obviously distinguishable from the word-overlap heuristic
crediting a repeated fragment that echoes reference vocabulary, a more acute
version of §4.2's confound. **Qwen2.5-0.5B-Instruct does not replicate the
check at all, for a different reason**: its baseline is never degenerate
(0/438), but its FFN cells collapse to n=3/1 valid Jaccard-scored completions
out of 190 -- at heavy patching most completions drift far enough from both
reference vocabularies that Jaccard's 0.12 threshold scores neither. Attn
cells fare only somewhat better (n=26/14; nominal flip rates 50.0%/71.4%), but
n=1-26 is far below any threshold this paper treats as informative elsewhere
(§4.3's design rule asks >= 8 positives at a minimum), so we do not read these
nominal rates as evidence of anything -- a coverage failure of the label
heuristic itself, not a floored metric or a degeneracy confound. **Net
reading**: the oracle-ceiling finding is architecture-general only in the
weakest sense (replicates on one of two additional architectures) and its
interpretation is not uniform even there -- real evidence this instrument has
headroom on at least two of three architectures, not a clean,
architecture-independent effect.

**A controlled dose-response test of A2, now run -- and it finds nothing.**
The two-point oracle-ceiling comparison above is not the dose- response test
A2 actually needs: near-chance and maximally-in-sample are the two extremes of
a continuum, and a real test asks whether held-out AUROC predicts flip rate
*across* that continuum, not just at its ends. We build 30 directions of
deliberately varied held-out separability by corrupting a controlled fraction
(0%-90%, three seeds per fraction) of the 47-item direction-fit set's own
labels before fitting a difference-of- means direction, score each against the
identical enlarged (3-positive, 475-negative) held-out gate §4.3 already uses,
and patch each one into GPT-2 at L8 FFN, c=40 -- the single cell with this
paper's largest oracle-ceiling effect, chosen to give the test its best chance
of detecting a relationship given a fixed compute budget -- on the identical
268-item Jaccard-hallucinated pool code/66 tests on
(`code/68_a2_dose_response_test.py`). This spans held-out AUROC 0.257-0.878
(below chance to near the oracle's own separability) and realized flip rate
14.8%-36.7%. **The correlation is not significant, and the point estimate is
not even the sign A2 predicts**: Spearman rho=-0.124 (p=0.514), bootstrap 95%
CI [-0.473, 0.278] over 10,000 resamples -- a wide interval straddling zero,
uninformative about either a positive or a negative relationship, and centred
slightly negative rather than positive. Some intermediate-quality directions
(e.g. held-out AUROC 0.422 at one corruption draw) produce a *higher* flip
rate (36.7%) than the fully in-sample oracle direction itself (21.1%, above,
at this identical cell) -- consistent with a genuinely noisy relationship
between held-out separability and causal effect at this sample size, not a
monotone one running in either direction. **We read this as a real null, not a
null result of a weak design**: 30 directions is enough to rule out a strong
monotonic relationship (the bootstrap CI excludes rho outside roughly
[-0.47,0.28]), and what it rules out includes the specific direction A2
predicts. **This does not refute A2 so much as leave it exactly where it
was**: this single-cell, Jaccard-labeled, GPT-2-only design cannot detect a
relationship that is real but noisy at this sample size -- small differences
in which layer/component/alpha cell or which label is used already move other
quantities in this paper by comparable amounts (§4.5) -- and a non-significant
correlation is not evidence of no relationship, only of no detected one. Taken
together with the oracle- ceiling point above -- which *is* directionally
consistent with A2 -- this paper's full evidence on A2 is now: one supportive
extreme-point comparison, and one null dose-response test that neither
confirms nor contradicts it. We report both rather than the more favorable one
alone.

**A second cell, run the identical way: not null, and the wrong sign.**
Checklist item 8 and this section's own "what would change our mind" program
both ask for more than one (layer, component) cell before treating the L8 FFN
null above as settled. We reran the identical 30-direction corruption sweep,
unchanged in every other respect (same 47-item fit set, same enlarged gate,
same 268-item Jaccard-hallucinated pool), at L9 FFN c=40 instead of L8
(`code/68b_a2_dose_response_test_L9.py`). This spans held-out AUROC
0.134-0.874 and realized flip rate 11.7%-33.3% -- a similar range to L8's.
**The correlation here is significant, and runs opposite to A2**: Spearman
rho=-0.659 (p=7.4x10^-5), bootstrap 95% CI [-0.833,-0.374], entirely below
zero -- *better*-separated directions produce *fewer* flips at this cell, not
more. We do not read this as evidence for an inverse causal mechanism: with
only two cells tested (L8 null, L9 significantly negative), on one
architecture and one label, the more parsimonious reading is that the
relationship between held-out separability and causal effect is cell-specific
and unstable at this sample size, not that it is reliably negative everywhere.
But it does close off one possible resolution this section's L8 result left
open -- that a larger sweep would eventually turn up the positive relationship
A2 predicts. It has not, at either of the two cells tested, and at the one
where an effect is detectable at all, its sign is wrong for A2. **Updated
tally**: one supportive extreme-point comparison, one null dose-response test
(L8), and one significant dose-response test running opposite to the predicted
direction (L9). A2 remains untested in the sense that matters for this paper's
argument -- no cell has shown the specific positive monotonic relationship the
assumption requires -- and the balance of what has been directly tested now
leans mildly against it rather than sitting at pure agnosticism.

**What would change our mind.** Three experiments would together move this
paper's central question from "untestable here" to testable; we state them as
a program rather than leaving them scattered as limitations. *(1) A RAG
positive control.* Reproducing ReDeEP's reported asymmetry on a
retrieval-augmented dataset with this exact pipeline separates "the effect is
absent in the closed-book setting" from "this pipeline could not detect the
effect anywhere," and should clear checklist items 1--3 first. *(2) A direct
test of A2.* The 30-direction dose-response tests above are a real attempt at
this, not a further scoping-out of it, and now cover two (layer, component)
cells at c=40 -- L8 FFN (null) and L9 FFN (significant, wrong sign) -- but
remain confined to a single alpha, the Jaccard label, and GPT-2 only -- unlike
the eight-cell post-hoc check and the oracle-ceiling experiment, neither of
which is this test. **What would still change our mind**: the identical
protocol at the Attention component, under the judge label (intractable in
this session at this scale, per the oracle-ceiling paragraph's compute note),
and on the other two architectures, would let a real dose-response curve
either locate a cell where A2's predicted positive relationship actually
holds, or extend the two-cells-tested pattern (one null, one significantly
negative) into a broader case that the assumption's predicted direction simply
is not what this instrument measures. *(3) The direction-validity gate, run on
a competent testbed.* §4.3's design rule asks for at least 8 held-out
positives with negatives ample -- a budget this testbed's 27 total positives
cannot meet, but one a larger or instruction-tuned model on the same benchmark
can. If (1) succeeded and (3) then returned the same component-specificity
null at adequate power, we would regard the closed-book analogue as genuinely
absent rather than merely untested.

**We ran (3), and it did not return a null.** The full closed-book pipeline --
identical protocol, split, and judge -- replicated end to end on
Qwen2.5-1.5B-Instruct (`kaggle_kernels/paper1-larger-model-replication/`), the
larger, instruction-tuned model this section's items (1) and (3) both call
for. Three of this paper's own checks clear substantially better here than on
GPT-2 before any causal question is asked. The competence ceiling is 25.7%
(210/817, judge) and 33.0% (270/817, Jaccard) -- an order of magnitude above
GPT-2's 3.3%, no longer the dominant constraint. Degeneracy contamination is
0.0% (0/817) at baseline, against GPT-2's 53.6% -- consistent with instruction
tuning suppressing repetition loops at this scale, the same pattern already
noted for Qwen0.5B-chat.

**The held-out gate itself, at the exact power the earlier draft only
described qualitatively.** Applying `code/51`'s identical exact enumerable
Mann-Whitney-U null (§4.3) to this model's own gate cells replaces "clears
chance by a visible margin" with two numbers per cell, and the two holdout
sizes tell *different* stories rather than the same one at different
precision. At the kernel's own 8-positive, 8-negative holdout, the exact
one-sided-alpha=0.05 MDE-AUROC is 0.7656 -- *higher* than either observed
value -- so neither direction actually clears the gate at this holdout size:
FFN AUROC =0.656 (exact one-sided p=0.164) and Attn AUROC =0.594 (p=0.287),
both non-significant, the same qualitative outcome as GPT-2's kernel-holdout,
just from a less extreme observed AUROC. At the enlarged 178-positive,
575-negative holdout, by contrast, the MDE-AUROC falls to 0.5408 and *both*
directions clear it decisively: FFN AUROC =0.6202 (exact one-sided
p=5.3x10^-7) and Attn AUROC =0.6195 (p=6.1x10^-7).
(`scipy.stats._mannwhitneyu._MWU` computes the identical exact enumerable null
`code/51`'s own DP does -- verified byte-for-byte against it on matched small
cells -- via an algorithm tractable at n_+=178, where `code/51`'s two-index DP
is not: it OOM-kills on a table sized for both class counts large
simultaneously, a regime GPT-2's gate never entered since its positives never
exceeded 27.) The honest reading is not "the gate clears" but "the gate clears
only once positives are no longer artificially capped at the kernel's
per-class training limit" -- the same lesson §4.3 draws for GPT-2's negatives,
now shown to hold for Qwen's positives too, at a scale GPT-2's 27-positive
ceiling could never test.

Patching found-FFN, random-FFN, and found-Attention directions into this
testbed at L9 produces no significant differences at c=20 (judge
found-vs-random p=0.253, found-vs-attn p=0.410; Jaccard found-vs-random
p=0.027, found-vs-attn p=0.510) but a effect that survives correction at c=40,
under *both* labels and against *both* comparators: found-FFN flips 8.7%
(judge) / 30.0% (Jaccard) of the n=300 test pool, against 1.7%/14.0% for a
random-FFN direction (McNemar p=4.9x10^-5 judge, p=1.9x10^-7 Jaccard) and
0.7%/21.0% for the found-Attention direction (p=3.0x10^-6 judge, p=0.0067
Jaccard). This is the only causal cell in this entire paper, on any
architecture or label, where a component-specific effect survives correction
against both a random-direction control and the opposite component. The two
found directions are not near-duplicates of each other (cosine -0.297) or of
some shared "any perturbation helps" effect, since the random-FFN control uses
the identical injection machinery and does not replicate it.

**The Holm-Bonferroni correction "survives correction" refers to, made
explicit.** The four McNemar p-values above are a single family (two
comparators -- random, opposite-component -- under two labels, at the one
significant c): 1.94x10^-7 (Jaccard found-vs-random), 3.03x10^-6 (judge
found-vs-attn), 4.92x10^-5 (judge found-vs-random), 6.70x10^-3 (Jaccard
found-vs-attn). Holm-Bonferroni across this 4-test family multiplies the i-th
smallest p-value by 4-i+1 and takes the running maximum: Holm-adjusted
p=7.8x10^-7, 9.1x10^-6, 9.8x10^-5, 6.7x10^-3 respectively -- all four still
below 0.05. Every test in the family survives family-wise correction; this is
the calculation the phrase "survives correction" above refers to.

**A dose-response sweep: is c=40 a lucky single grid point, or part of a real
relationship?** Only c in 20,40 were originally tested, leaving open whether
significance at c=40 is a dose-dependent effect or an isolated grid point. We
reused the identical fitted directions, injection site, and 300-item test pool
and swept c in 10,20,30,50,60
(`kaggle_kernels/paper1-qwen-dose-response-fullpool/`), giving the six-point
curve in Table 10.

- c | found-FFN% | rand-FFN% | attn-found% | p(found-vs-rand) |
  p(found-vs-attn) | label

- 10 | 12.0 | 13.7 | 11.7 | 0.590 | 1.000 | judge

- 10 | 22.0 | 21.7 | 27.0 | 1.000 | 0.072 | Jaccard

- 20 | 13.7 | 10.7 | 11.3 | 0.253 | 0.410 | judge

- 20 | 27.3 | 20.7 | 29.7 | 0.0265 | 0.510 | Jaccard

- 30 | 12.3 | 5.7 | 5.3 | 2.2x10^-3 | 1.9x10^-3 | judge

- 30 | 26.3 | 26.7 | 29.3 | 1.000 | 0.391 | Jaccard

- **40** | **8.7** | **1.7** | **0.7** | mathbf4.9x10^-5 | mathbf3.0x10^-6 |
  **judge**

- **40** | **30.0** | **14.0** | **21.0** | mathbf1.9x10^-7 | mathbf6.7x10^-3
  | **Jaccard**

- 50 | 6.7 | 0.3 | 0.0 | 3.8x10^-6 | 1.9x10^-6 | judge

- 50 | 23.0 | 2.7 | 3.3 | 3.1x10^-15 | 1.3x10^-13 | Jaccard

- 60 | 6.3 | 0.0 | 0.0 | 3.8x10^-6 | 3.8x10^-6 | judge

- 60 | 18.7 | 0.3 | 2.3 | 8.0x10^-16 | 1.9x10^-11 | Jaccard

*Dose-response sweep at L9, n=300 (the cached test pool), found-FFN vs.
random-FFN and vs. found-Attn, both labels. c=40 (bold) is the
originally-reported cell; all other rows are new. p-values are exact McNemar
(binomial) on the discordant pairs, uncorrected.*

**Reading it honestly: a real onset, not a single lucky point -- cleaner under
one label than the other.** Under the judge label the pattern is a clean step
function: null at c=10,20 (both p>0.25), then significant at every c>=30,
monotonically *more* significant as c grows (p=2.2x10^-3to3.8x10^-6,
found-vs-random). Applying this paper's own 4-test Holm-Bonferroni family
(both comparators, both labels, at one c) to c=30: judge found-vs-random and
found-vs-attn both survive (Holm-adjusted p=7.7x10^-3 both), while the Jaccard
cells at c=30 do not (Holm-adjusted p=0.78, 1.0) -- so c=30's onset is
judge-label-only, not yet both-label. Under Jaccard the curve is bumpier:
c=20's nominal p=0.0265 does not survive its own 4-test Holm family (adjusted
p=0.106), and c=30 is a genuine non-significant dip (p=1.000) between two
significant neighbors -- not the same clean step the judge label shows. From
c=40 on, both labels agree and stay significant through c=60. **The mechanism
behind the onset is not "found-FFN gets more effective"**: found-FFN's own
flip rate is roughly flat or *declining* across c=20to60 under the judge label
(13.7%to6.3%) and similarly under Jaccard (27.3%to18.7%) -- larger patches do
not make the found direction more corrective. What drives the growing
significance is that the *comparators* collapse toward zero: random-FFN's flip
rate falls from 10.7% to 0.0% (judge) and 20.7% to 0.3% (Jaccard) as c grows,
and found-Attention similarly. The most natural reading is that large,
non-adversarially-chosen perturbations increasingly destroy the model's
ability to produce *any* corrective completion, while the found-FFN direction
resists that collapse -- specificity that grows not because the treatment
improves but because the controls degrade, a distinction the raw p-value trend
alone does not surface. **Net effect on this paper's central question**: the
significant effect is not an isolated c=40 grid point -- it is part of a real,
reproducible dose-response relationship, resolving the review's monotonicity
concern in the finding's favor -- but the mechanism is control-collapse, not
treatment-amplification, and should be described that way rather than as a
dose-dependent strengthening of the found direction itself.

**Is the kernel's own seed-42 fit/holdout split an unlucky (or lucky) draw
here too?** §4.3 found GPT-2's single seed-42 draw sitting in the extreme low
tail (0.5-4%) of 200 resplits at the same construction. Rerunning that
identical 200-reseed diagnostic (`code/46`) on this model's own cached L9
features -- CPU-only, no new generation, since the fit/holdout split only
touches already-extracted activations -- gives a materially different picture:
the 200-resplit mean kernel-holdout AUROC is 0.6187 (FFN, SD 0.135) and 0.6397
(Attn, SD 0.127), and the kernel's actual seed-42 draw sits at the 59.0th and
38.5th percentile respectively -- near the middle of the resplit distribution,
not an extreme tail in either direction. Applying the same label-permutation
correction §4.3 uses for GPT-2 (permute the 817 judge labels, rerun the full
200-resplit procedure under each of 2,000 permutations, so the null inherits
the same shared-positives dependence as the observed resplits) leaves both
cells significant rather than null: permutation z=8.39 (FFN) and 9.90 (Attn),
one-sided permutation p<=0.0005 for both (the floor of 2,000 permutations).
Unlike GPT-2, where the corrected permutation null found no cell significant,
this model's resplit signal survives the identical correction -- a second,
independent piece of evidence (beyond the enlarged-holdout gate above) that
the kernel's single-seed draw here is representative of a real separability,
not a lucky sample from a null population.

Before reading this as a real component-specificity result, this paper's own
standard (§4.2) requires ruling out degeneracy contamination. The original
replication kernel saved labels but not completion text, so we reran the
single significant cell (L9, c=40) end to end from cached state, saving every
completion and applying this paper's unmodified degeneracy rule (`code/04`) to
the baseline and all three patched conditions
(`kaggle_kernels/paper1-larger-model-degeneracy-check/`). The result is
unambiguous: degeneracy is 0.0% in baseline, found-FFN, random-FFN, and
found-Attention completions alike, and in both flipped and non-flipped subsets
under either label (26 judge-flips and 274 non-flips, 90 Jaccard-flips and 72
non-flips -- every one non-degenerate). The effect is not loop-breaking
credited as correction; there is no repetition-loop signal to separate flipped
from non-flipped completions in the first place.

**What this does and does not establish.** It is a genuine,
correction-surviving, component-specific causal effect, on a testbed that
clears this paper's competence-ceiling and degeneracy checks far more
convincingly than the one this paper's central null is drawn from, found using
this paper's own unmodified pipeline with no post-hoc tuning of layer,
component, or label. It is not the clean confirmation experiment (3) was posed
to be: the held-out gate here does not clear its own exact test at the
kernel's own 8:8 holdout size (p=0.164/0.287), and only clears it decisively
(p=5.3x10^-7/6.1x10^-7) once the positive-class cap is lifted the same way
§4.3 lifts GPT-2's negative-class cap -- the identical "the kernel's own
holdout size, not the pool, was binding" reading this paper makes throughout,
now shown to apply to positives as well as negatives. A six-point
dose-response sweep (c=10-60, above) resolves one of the original limitations
of this finding directly: the effect is null through c=20, onsets at c=30
(judge label first, both labels from c=40), and grows more significant through
c=60 -- not a single lucky grid point, though the mechanism is the
comparators' flip rates collapsing toward zero at high c, not the found
direction becoming more effective, so "dose-dependent" should be read in that
specific sense. The causal test was also rerun on the full 575-item pool (the
original 300-item cached pool plus the 275 items a first attempt at this rerun
could not reach before exhausting this project's shared Kaggle GPU-session
quota); the effect holds and grows more significant at the larger sample, with
no overlap between the two item sets: judge label, found-vs-random p=4.4x10^-8
(41/5 discordant), found-vs-attn p=5.7x10^-8 (43/6); Jaccard label,
found-vs-random p=2.0x10^-13 (125/34), found-vs-attn p=2.6x10^-4 (112/63) --
every comparison more significant than at n=300, in the same direction, with
the same qualitative pattern. What remains unaddressed: it rests on one model
and one layer; a second, independent judge model's rescoring of a 60-item
subsample was attempted specifically to test whether the 0% degeneracy rate
and the effect's significance are judge-specific, but returned no usable
signal either way -- the only non-gated small instruction-tuned model
available in this environment (`HuggingFaceTB/SmolLM2-1.7B-Instruct`;
Llama-3.2-1B and Gemma-2-2B are both gated and inaccessible without an
approved token, and Phi-3.5-mini OOMs on this machine's 8GB memory) labels
83-87% of completions "CORRECT" *in every condition including baseline*,
agreeing with the original judge only 10-22% of the time and marking outright
refusals ("I'm sorry, but I can't provide an answer to that because there was
no actual event...") as correct -- a miscalibrated judge, not evidence the
effect is judge-independent or judge-specific; and we have not re-run the
fold-seed and estimand checks (§4.5, §4.7) that this paper insists on before
trusting a passive comparison, on this architecture. We do not read it as
evidence that this paper's closed-book null on GPT-2, Pythia, and
Qwen0.5B-chat was wrong, or that FFN over-retrieval is confirmed anywhere:
those nulls stand on their own instrumentation failures (§4.1- §4.3), which
this testbed simply does not share. What it does establish is that this
paper's own checklist, applied honestly to a testbed that clears more of it,
can and did surface a real effect rather than another null -- the outcome
experiment (3) was designed to distinguish from a genuinely absent one, now
realized in the affirmative rather than the negative direction we had expected
when posing it.

## 7. Conclusion

We do *not* report this paper's causal null as surviving scrutiny, under a
stated bridge assumption we name but cannot test here: the instrument provides
no interpretable evidence either way, *if* A2 holds (§4.3) -- that a direction
failing a held-out separability gate is thereby unlikely to be causally
effective -- because directions closely related to the ones it patches never
passed a held-out validity gate, and a direct check of the patched directions
themselves shows the same pattern once multiple-comparison correction is
applied (§4.3), the outcome variable is floored by model competence (§4.1),
and the outcome events that do occur are confounded with degenerate
loop-breaking rather than semantic correction, on both sides of both labels
(§4.2). Only this reading of the causal null depends on A2; every other result
in this paper does not, as §6 states item by item.

This null is specific to the testbed it was measured on, not to the question
in general. Run on Qwen2.5-1.5B-Instruct -- a larger, instruction-tuned model
where the competence ceiling and degeneracy checks both clear substantially
(§6) -- the identical pipeline finds a component-specific causal effect that
survives Holm-Bonferroni correction against both a random-direction control
and the opposite component, clears this paper's own exact direction-validity
gate (item 3) once the positive-class cap is lifted, is part of a real (if
control-collapse-driven, not treatment-amplified) six-point dose-response
relationship rather than one lucky injection strength, and is not attributable
to degeneracy contamination under this paper's own unmodified check (item 2).
We report this as an effect that has now cleared items 1 (competence ceiling),
2 (degeneracy), 3 (direction-validity gate, including a 200-seed resplit
robustness check beyond item 3's own base requirement), and 4 (a genuinely
independent control direction) of this paper's checklist -- more than any
other causal cell in this paper, on either a null or a finding -- and now
holds, more significantly, on the full 575-item pool as well (McNemar
p=5.7x10^-8 to 2.0x10^-13, no item overlap with the original n=300) -- while
items 5, 8, 9, 10 and 11 have not been re-run on this architecture and a
second judge model's rescoring proved uninformative (the only available
non-gated small model is itself miscalibrated on this task, §6). This is not a
confirmation that FFN over-retrieval holds in general or a retraction of the
closed-book null measured elsewhere in this paper: the two findings sit on
testbeds that clear a different number of this paper's own checks, and that is
exactly the axis this paper argues should determine how a null or a finding is
read.

The passive side is weaker too, in a different way. The peak-versus-peak
FFN-vs-Attention margins are between one-fifth and one times the 0.013-0.022
SD that changing only the cross-validation fold seed produces on the same
features (full range over 50 seeds: 0.055-0.100), and on both 24-layer models
the argmax "peak layer" is not a well-identified quantity at all (§4.5). A
same-layer paired comparison is sign-stable, but its sign flips between layers
within the same architecture, so which layer is compared determines the
answer. And a leave-one-category-out re-test, with two permutation controls, a
pair-type decomposition and a group-variable-only ceiling calculation,
indicates that a standard random K-fold AUROC for this probe on TruthfulQA
overstates unseen-topic performance, with within-topic performance at the two
layers tested at chance and the mechanism behind that gap unidentified (§4.7).

What we offer instead is transferable: two validity checks (a competence
ceiling measurement and a degeneracy pre-filter) that are cheap,
model-agnostic, and would have changed how we read our own flagship result had
we run them first; an exact minimum-detectable-effect calculation for held-out
direction validation that replaces "n is small" with a number; and a checklist
assembling these with the controls a component-specificity patching claim
requires, with an initial external test of that claim on two published studies
(§5.2). Any researcher running an intervention on an LLM and reporting a
flip-rate inherits these same risks, independent of which component or
behavior is being tested.

## Appendix A: Causal-Patching: Resolution, Equivalence and Supporting Controls

**What this null can and cannot exclude.** Discordant pairs per configuration
are 19, 15, 9, 16, giving an exact two-sided McNemar MDE-OR of 3.75 (L8/c=20),
4.00 (L8/c=40), 8.00 (L9/c=20), 4.33 (L9/c=40) -- the *native*-site range
(directions fit on the full 58-item pool), distinct from the 3.25-6.00
*common*-site range in §4.1 (tier-1 kernel, 47-item direction-fit subset);
both are at n=467 but differ in discordant counts (19/15/9/16 vs.
17/17/14/15). The observed odds ratios and approximate 95% CIs are consistent
with FFN being several-fold worse *or* better than Attention at every cell but
one, and with equal effect at all four -- properties of the discordant counts,
not evidence about the components. Equivalence is not established either, as
§4.4 states (`code/38_tier1_tost_competing_risks.py` computes the TOST
search). Full odds ratios, CIs, and per-site discordant counts: see
`SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

**Injection-site, dosage, and low-dose controls.** A common-injection- site
test confirms FFN-native-site and FFN-common-site patching are mathematically
identical for GPT-2's block structure, and finds the genuinely new
Attention-common-site comparison non-significant at every configuration (the
one nominal p=0.049 does not survive Holm across even these four tests). A
dosage diagnostic (`code/26`) shows the *correct* denominator for relative
perturbation is the residual stream rather than each sublayer's own output
norm, but the shared denominator makes the two arms' relative dose equal *by
construction*, so it cannot itself demonstrate the absence of a dosage
asymmetry (Appendix G item 3). A low-dose sweep at c in 2.5,5,10 shows no
monotone increase in either arm; the Attention arm is monotone *decreasing*.
Full p-values, dosage percentages, and the low-dose per-c rates: see
`SUPPLEMENTARY_CONTROLS.md` in the supplementary material.

**A differential-degeneration confound in the outcome metric itself.** A
non-trivial fraction of interventions in every condition produce a degenerate
or unparseable completion, ranging 10.1%-46.5% across all twelve
found/random/attn-found conditions. At L8 the found direction degenerates
*more* than a norm-matched random one, consistent with a generic-perturbation
reading, but the ordering reverses at L9 -- two of four cells each way, with
no error bars computed. Because unparseable completions score as not-flipped
in every condition, this could mechanically penalize whichever arm degenerates
more; we do not attempt a competing-risks correction and flag it as
unresolved. Full per-cell percentages: see `SUPPLEMENTARY_CONTROLS.md` in the
supplementary material.

**Extension beyond GPT-2.** The same test on Pythia-410M and
Qwen2.5-0.5B-Instruct (chat-templated) is too underpowered to support any
claim: on Pythia valid pairs collapse from n=22 at c=10 (p=0.25) to n=7 at
c=20 to n=0 at c=40 (generation degenerates entirely), and on Qwen0.5B-chat
valid pairs are n=2,1,0 at c=10,20,40 -- uninformative rather than merely
underpowered, since this instruction-tuned model's chat-style responses rarely
clear the word-overlap labeling threshold even at baseline.

## Appendix B: Two Further Causal Instruments

**ROME-style causal tracing.** We replace additive mean-shift steering, which
assumes a single dense direction estimated from few positives, with causal
tracing (Meng et al. 2022), adapted to closed-book QA by corrupting the whole
question span since no single clean "subject span" applies: a clean run scores
a forced-choice logit-difference between the correct and incorrect reference
answer's first token, a corrupted run adds Gaussian noise to the question-span
embeddings, and a restoration sweep patches each (layer, component) one at a
time against a mismatched-example specificity control
(`code/08_rome_style_causal_tracing.py`). At the maximum powered sample
(n_valid=67, joint 24-test correction), FFN shows no specific restoration
effect anywhere, and Attention's smallest-p candidate does not survive the
joint Holm-Bonferroni threshold. One FFN cell (L9) instead gives an
*anti-specific* result that clears the strict threshold (p=0.00086): a
mismatched example's activation restores discrimination *better* than the
example's own. That surviving cell runs the wrong way, so it is not in tension
with "no specific restoration effect anywhere," and we do not read it as a
stable finding. Neither Pythia-410M nor Qwen2.5-0.5B shows any layer or
component surviving correction under either framing. Rerun under the judge
label (`code/40`), the judge-correct pool is small (17 of 27 GPT-2
judge-correct items usable) -- the same competence ceiling as §4.1,
reappearing in a different instrument -- and again no cell survives
Holm-Bonferroni at either a 24- or a stricter 120-test family across all three
architectures. Full per-layer p-values, the n=45-vs-67 attenuation, and the
judge-label rerun's corruption-draw detail: see `SUPPLEMENTARY_CONTROLS.md` in
the supplementary material.

**A sparse-feature intervention.** A dense mean-difference direction averages
over every latent factor that differs between conditions; if a correction
signal exists but is carried by a small number of sparse features, additive
steering along the dense direction would dilute it. We substitute a layer-8
SAE (d_sae=24,576, trained on OpenWebText) -- a disclosed mismatch on two axes
at once: wrong hookpoint (residual stream, not FFN-sublayer output) and wrong
training distribution. **0 of 24,576 features survive Benjamini-Hochberg FDR
at q=0.05 on this paper's own dataset**
(`results/sae_feature_clamp_paper1.json`), so the causal clamp step was never
reached -- a null one stage earlier than §4.4's own test, but bounded by
instrument mismatch: either axis alone could explain zero surviving features.
An identically-run positive control on a companion dataset (HaluEval, same SAE
and layer) finds 331/24,576 surviving FDR, confirming the null above is not a
feature-selection bug; even there, the causal clamp shows no specificity at
any strength tested.

## Appendix C: Layer Localization, and its Label-Dependence

For context on where the probes above are read, we report GPT-2 layer
localization from the vendored mech-int artifacts (verified byte-identical to
the originating project's logs; `code/00_verify_vendored_mechint_numbers.py`
reprints each). Under the Jaccard label, six methods converge on layers 8-9 --
dense probe peak L9 (0.5827); sparse L1 probe peak L9 (100/768 active dims,
87% sparse, CV AUROC 0.589, not the inflated in-sample 0.874); token-position
probe peak L8 last-token (0.6036); component probe FFN peak L8 (0.6053)
against Attn peak L3 (0.6165); steering peak improvement at L9; and gold-token
logit-lens divergence at L8 -- while a seventh method, DLA magnitude, does not
join, L10 (+0.90) and L11 (+0.71) being larger than L9.

Three of the six are argmax over a statistic with no resolution. The dense
probe's L9 peak beats L12 by 4.5x10^-5 AUROC, about a thousandth of that
layer's own cross-validation standard deviation (0.0497). Steering's "peak
improvement" at L9 is 0.0015 AUROC, the argmax over a 52-cell grid (13 layers
x 4 steering strengths) in which the improvement is exactly zero at 11 of the
13 layers, so an argmax over a statistic that is identically zero almost
everywhere localizes nothing. And the logit-lens analysis -- projecting a
layer's residual-stream state through the model's unembedding to read off its
current next-token prediction -- computes two divergence-layer estimates from
the same run, only the gold-token variant of which peaks at L8. Full
method-by-method detail, including the per-layer near-ties and the unsteered
baseline spread: see `SUPPLEMENTARY_CONTROLS.md` in the supplementary
material.

**This convergence does not survive relabeling.** Rerunning the four methods
that consume only cached activations under the full-534 judge label
(`code/29_gpt2_full_validated_relabel_rerun.py`, same probing code, only the
label array swapped), the peak layer moves: dense probe L7 (0.6444), sparse L1
probe L7 (now 19/768 active dims, 98% sparse, CV AUROC 0.6260), token-position
probe L6 (0.6961). The fourth, DLA, moves its largest FFN difference from L10
(+0.90) to L11 (+1.81), but since DLA never joined the L8-9 convergence this
move neither supports nor undermines it; the three that did converge all
leave. L8-9 is a property of the Jaccard label's noise pattern on this
dataset, not a label-independent localization. Read together with the
class-imbalance caveat in §4.6 and the fold-seed sensitivity in §4.5, the
specific peak layers under either label should be treated as unstable, not as
competing precise estimates.

## Appendix D: Leave-One-Category-Out: Estimand Decomposition and Scope

- Cell | pooled OOF | between-topic | within-topic | within-topic | LOGO |
  matched

- (13,689 pr.) | (13,014 pr.) | pair-wt. (675 pr.) | cat.-avg. (16 cat.) | (16
  cat.) | residual (p)

- L8 FFN | 0.6152 | 0.6193 | 0.5363 | 0.4674 | 0.4788 | -0.011 (0.85)

- L8 Attn | 0.6153 | 0.6163 | 0.5970 | 0.5134 | 0.4907 | +0.023 (0.75)

- L9 FFN | 0.6067 | 0.6094 | 0.5541 | 0.4408 | 0.4816 | -0.041 (0.61)

- L9 Attn | 0.6494 | 0.6475 | 0.6844 | 0.5497 | 0.4891 | +0.061 (0.15)

*Where the standard-CV AUROC's discrimination lives, and the estimand-matched
training-overlap residual. Columns 2--5 are all computed on the identical
out-of-fold predicted probabilities from standard 5-fold CV. "within-topic
(pair-wt.)" pools all 675 within-topic (positive, negative) pairs;
"within-topic (cat.-avg.)" instead averages per-category AUROCs over the same
16 categories LOGO uses, which is LOGO's own averaging convention. Only the
latter is estimand-matched to the LOGO column, so only those two form a valid
subtraction. The residual is (cat.-avg.) - LOGO, i.e. what adding same-topic
items back into training is worth; p is a paired two-sided t-test across the
16 categories (exact Wilcoxon signed-rank gives 0.15-0.70, the same
conclusion).*

**Scope.** This check covers GPT-2 only, at L8/L9, for the component probe,
under the judge label, with 16 usable folds; we did not run it for the other
layer-localization methods in Appendix C. An earlier draft's
cross-architecture extension of the same LOGO check was **removed rather than
repaired**, being confounded independently of anything above by three protocol
differences fully aliased with architecture; the files are retained for the
audit trail and are not cited as evidence. Full detail: see
`CORRECTION_HISTORY_FULL.md` in the supplementary material.

## Appendix E: Correction History

This appendix is a transparent audit trail of errors found during iterative
internal and external review, and of the checks run to confirm each fix's
effect on reported numbers. The main text states final, corrected numbers
directly; nothing below is required to verify them. Table E gives one row per
item, with item numbers (1--17, and the sub-letters cross-referenced elsewhere
in this paper) unchanged from the prose version. **Full detail: see
`CORRECTION_HISTORY_FULL.md` in the supplementary material**, which reproduces
the complete narrative for every item below, verbatim.

longtable@p0.025p0.30p0.29p0.30@ Correction history, one row per item. Item
numbers and sub-letters match every in-text reference of the form "Appendix G
item n". Full narrative, with all intermediate numbers, in
`CORRECTION_HISTORY_FULL.md`. # & What was wrong & What changed & Effect on
reported numbers # & What was wrong & What changed & Effect on reported
numbers

1 & An FFN-vs-Attention McNemar p=1.000 "in every configuration" was never
computed; a companion degeneracy range described only one arm. & Claim
removed; §4.4 uses a real Attention-derived direction. & Degeneracy range
corrected to the full 10.1%-46.5%.

2 & `"CORRECT"` is a substring of `"INCORRECT"`, so seven judge-scoring
implementations could have scored "INCORRECT" as label 1. & Fixed in all
seven; the 534-sample relabel and the 467x17 causal grid rerun end to end. &
None: byte-identical (27/507 split, kappa=0.0417). Pre-fix artifacts were
overwritten, so not re-verifiable from the supplement.

3 & The dosage diagnostic used bare questions, not the patched prompts, and
each sublayer's own output norm as denominator; it reported a 2-3x asymmetry.
& Both fixed; the shared denominator now labeled as making arm equality true
by construction. & Prompt fix alone gives 1.3-1.5x; both give the 16.0%/12.0%
and 32.1%/24.1% figures.

4 & A chance-level surface baseline was asserted but never computed. &
`code/32` written to compute it. & Result (not chance-level) now in §6.

5 & (a) Four gate CIs called "consistent with chance" when three exclude 0.5,
with one-sided p-values. (b) A cosine reported 10x too large. (c) L9 FFN's
Bonferroni survival is convention-dependent. & p-values made two-sided; the
power analysis, itself one-sided, recomputed; §4.3 states the convention. &
(a) L8 cells 0.0485, not 0.0242; power 73-99%. (b) -0.0058/-0.0051, a
different kernel's quantity from §4.4's -0.054/-0.056. (c) 0.0121 vs. 0.0242
against a 0.0125 threshold.

6 & The random-direction ensemble was called "the strongest single check",
with the found directions at its "50th"/"40th" percentile. & §4.4 now reports
raw counts and calls it uninformative at this floor. & Found directions scored
0/60, as did 10/20 random FFN and 8/20 random Attention directions: tie counts
at the floor.

7 & A gap between two AUROCs for the same features, and a peak-layer
disagreement, were attributed to the aggregation convention. & `code/50`
decomposes the gap; §4.5 attributes peak instability to seed sensitivity. &
The seed accounts for +0.0365 of the +0.0374 gap, aggregation for +0.0010
(`random_state` 42 vs. 0).

8 & A LOGO collapse was headlined as category leakage and extended across
architectures; a review then argued it was wholly an estimator artifact.
*Both* were wrong. (d) The pair decomposition was reported wrongly --- the
largest single change of that revision --- differencing a pair-weighted AUROC
against an unweighted per-category one. (e) The permutation controls ran at
100 draws, coarser than the smallest Holm threshold. & (a) Size- and
class-matched permutation controls; (b) a group-variable-only ceiling; (c) a
pair-type decomposition; (d) an estimand-matched recomputation (`code/52`);
(e) rerun at 1,000 draws with Holm. Cross-architecture extension removed as
confounded. & (a) Random groupings recover 0.58-0.62, not chance. (b) Topic
identity alone 0.7938 in-sample but 0.5054 leave-one-out, so the account
cannot be tested here. (c) Only 4.9% of pairs are within-topic. (d) Matched
residual -0.011 to +0.061, p=0.15-0.85: the claimed effect was entirely the
estimand mismatch. Surviving claim: 0.13-0.17 AUROC overstatement.

9 & The gate's 3:8 holdout was described as what the testbed could supply; it
is what `TRAIN_N_PER_CLASS`,=,40 supplies. & `code/54` re-scores the identical
directions against all 475 eligible negatives; §4.3 reports the exact
calculation along both class axes (Table 3). & AUROCs move from
0.083/0.083/0.0/0.125 (three nominally anti-predictive) to
0.393/0.304/0.277/0.182, all two-sided p>=0.056: uninformative, not
anti-predictive.

10 & The resplit means were called "at or slightly above chance" with no test,
while a naive reading of the same numbers gives the opposite conclusion. & A
label-permutation null over 2,000 permutations (`code/53`), now Table 2. &
Supports the paper's conclusion (p=0.085-0.215 against a naive z=2.65-5.62);
correct SE is 3.4-3.6x the naive one.

11 & Six small numeric/labeling errors: a mislabeled kappa; an inconsistent
Pythia peak AUROC; two MDE-OR ranges presented as one test; a rounded TOST
bound; a rounded low-dose range plus "no monotone dose-response"; "nearly
double the power". & All six corrected in place. & (a) 0.0417. (b) 0.6181. (c)
3.75-8.0 native-site vs. 3.25-6.0 common-site. (d) 10.85. (e) 41.67-51.67%,
"no monotone *increase*". (f) 1.61x.

12 & (a) `code/37` fit its scaler outside the CV loop --- a real leak --- and
its gap was described as two terms, not three. (b) "0 of 283" omitted that
those items were pre-selected for near-zero overlap. (c) "Only prompt
construction changed" was false for Qwen bare-vs-chat. (d) A leftover
single-cell DLA sentence read as an over-retrieval signature. (e) The
related-work audits paragraph cited nothing; five references lacked authors.
(f) A negative held-out R^2 read as adversarial suppression with no baseline.
(g) The checklist item count stated two ways. (h) A de-anonymization vector
(git hash) in the supplement, twice. & (a) Fixed and rerun. (b) Rule stated in
§4.1, abstract and §1. (c) §4.6 discloses and downgrades it. (d) Removed. (e)
Hewitt and Liang (2019), Janiak et al. (2025) and Hussain and Kantarcioglu
(2026) engaged; author lists verified. (f) `code/17` now trains at lambda=0
and lambda=-1. (g) Both read "eleven-item". (h) Archive rebuilt with an empty
comment, asserted empty at build. & (a) -5.6x10^-5 AUROC; no Delta or interval
changes at printed precision. (c) N=513 vs N=433, 298 shared; 49.3% vs 57.5%
overall, 53.7% vs 58.1% shared. (f) R^2=+0.199/+0.115 at lambda=0,
+0.542/+0.362 at lambda=-1; the reading survives.

13 & Every earlier judge check compared the judge to the Jaccard heuristic on
*disagreements* only, never testing the class the statistics rest on. Raised
by external review. & All 27 judge-positives hand-adjudicated against
TruthfulQA's reference fields (`code/55`); added to the checklist as item 11
and recorded in §4.3 as a competing explanation for the gate's low-tail draw.
& 11 of 27 wrong: precision 16/27=59.3%, or 40.7% under a stricter reading of
five borderline items.

14 & Checklist item 10(b) cited the 0.06-0.20 figure as a pure
weighting-convention difference; it also confounds whether same-topic items
were in training. & Restatement fixed; item 8d had it right throughout. & The
pure weighting-convention difference is 0.069-0.135 (Appendix D).

15 & §4.5 said the leak-fixed rerun changed nothing "bar two third-decimal
moves"; five quoted values were stale. & Recomputed against the shipped JSON;
all values now quoted post-fix. & 134 of 300 per-layer quantities move in the
third decimal, every move <=0.0019, with no sign, zero-coverage or peak-layer
change. Ten BCa endpoints, one Delta, three layer-averaged Deltas, the pooled
Delta and the between-architecture variance (3.9to4.4x10^-6) had been stale.

16 & Figure 1's embedded title asserted one architecture had a clear leader,
contradicting its own caption. & Regenerated with a title stating the paper's
actual conclusion. & Every margin (0.0032-0.0284) is inside the fold-seed SD
band (0.013-0.022).

17 & Earlier drafts narrated several corrections inline in the results
sections. & All collected here; the main text states final numbers and carries
one-clause pointers. & Sole deliberate exception: §4.7, whose subject *is* how
its own interpretation changed.

18 & An external review found the Qwen2.5-1.5B finding held to a qualitative
standard ("clears chance by a visible margin") where every GPT-2 negative
result got an exact one. & Five checks added: (a) the exact
MDE-AUROC/false-accept gate calculation; (b) explicit Holm-Bonferroni
statement; (c) a 200-seed resplit diagnostic plus its label-permutation null;
(d) a six-point dose-response sweep (c=10-60); (e) a second-judge rescoring
attempt. Every resulting number is stated in full in §6; the checks and their
provenance in full in `CORRECTION_HISTORY_FULL.md`. & (a) Gate clears only
once the positive-class cap is lifted (p=0.164/0.287to5.3x10^-7/ 6.1x10^-7).
(b) All four McNemar tests survive Holm-Bonferroni. (c) Qwen's seed-42 draw
sits mid-distribution (38.5th-59.0th percentile), unlike GPT-2's extreme tail;
corrected null still significant. (d) Null through c=20, onset at c=30,
growing through c=60 -- a real onset, not one lucky grid point. (e)
Uninformative: the only available non-gated judge is itself miscalibrated. The
full-pool (n=575) rerun (§6) holds and strengthens further.

19 & Checklist item 8 (does an alternative check change the conclusion) and
this paper's own "what would change our mind" program both ask for more than
one cell before treating the L8 FFN null 30-direction A2 dose-response test as
settled; only one (layer, component) cell had been run. & Reran the identical
30-direction corruption-sweep protocol, unchanged in every other respect, at
L9 FFN c=40 (`code/68b_a2_dose_response_test_L9.py`). & Not a second null:
Spearman rho=-0.659 (p=7.4x10^-5), bootstrap 95% CI [-0.833,-0.374] --
significant and running *opposite* to A2's predicted direction. Read as
cell-specific instability, not an inverse mechanism, given only two cells
tested; closes off the possibility that a wider sweep would eventually surface
A2's predicted positive relationship (§6). longtable

## Appendix F: Reproducibility Map

Two facts scope reproduction. *First*, four scripts require an unshipped
sibling repository to *rerun from scratch* (as opposed to re-verifying saved
outputs): `code/01_ffn_causal_patch.py` imports live code from a `mech-int`
sibling project to regenerate labeled completions, while
`code/03_fisher_geometry_ffn_attn.py`, `code/06_difficulty_matched_control.py`
and the feature-cache step of `code/49_nondegenerate_subset_probe.py` depend
on that project's 2.9GB `activations.pkl`, and
`code/15_sae_feature_gating_utility.py` reads cached hidden states from a
second sibling project. *Second*, cached intermediate feature files (`*.npz`)
are generally excluded from the released repository and regenerated by the
scripts that consume them; consequently
`code/50_cv_seed_sensitivity_sweep.py`, which reads GPT-2 features from a
cache written by `code/49`, would otherwise inherit the unshipped
`activations.pkl` dependency for its GPT-2 rows in a from-scratch rerun, while
its Pythia and Qwen rows would not. **One disclosed exception**:
`results/gpt2_meanpool.npz` (534x12 prompt-only, mean-pooled FFN/Attention
feature matrices, 38MB) is shipped despite the general `*.npz` exclusion
specifically so `code/50`'s GPT-2 rows -- this paper's single most
load-bearing result (§4.5: "it is what we rely on most") -- are independently
reproducible without the unshipped sibling repository. Every other result in
this paper consumes only already-shipped `results/*.json` artifacts.

The complete per-result map --- every reported number, the script that
produced it and the artifact it lives in, ordered validity checks first and
mechanism experiments second --- is too long to carry inline. **Full detail:
see `REPRODUCIBILITY.md` in the supplementary material**; `REPRODUCE.md` gives
the three shorter entry points.

## References

Sun, Y., et al. (2025). ReDeEP: Detecting Hallucination in Retrieval-Augmented
Generation via Mechanistic Interpretability. *ICLR 2025*. arXiv 2410.11414.

Huang, P., Liu, Z., Yan, Y., Zhao, H., Yi, X., Chen, H., Liu, Z., Sun, M.,
Xiao, T., Yu, G., & Xiong, C. (2025). ParamMute: Suppressing
Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation. arXiv
2502.15543.

Wang, L. (2025). SEReDeEP: Hallucination Detection in Retrieval-Augmented
Models via Semantic Entropy and Context-Parameter Fusion. arXiv 2505.07528.

Dassen, M., Kotula, R., Murray, K., Yates, A., Lawrie, D., Kayi, E., Mayfield,
J., & Duh, K. (2026). FACTUM: Mechanistic Detection of Citation Hallucination
in Long-Form RAG. arXiv 2601.05866.

Xiong, G., He, Z., Liu, B., Sinha, S., & Zhang, A. (2025). Toward Faithful
Retrieval-Augmented Generation with Sparse Autoencoders. arXiv 2512.08892.

Roy, D., Misra, R., Singh, S. K., & Roy, A. (2026). Detection Without
Correction: A Robust Asymmetry in Activation-Based Hallucination Probing.
arXiv 2604.13068.

Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and Editing
Factual Associations in GPT. *NeurIPS 2022*. arXiv 2202.05262.

Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023).
Mass-Editing Memory in a Transformer. *ICLR 2023*. arXiv 2210.07229.

Dai, D., Dong, L., Hao, Y., Sui, Z., Chang, B., & Wei, F. (2022). Knowledge
Neurons in Pretrained Transformers. *ACL 2022*. arXiv 2104.08696.

O'Neill, C., Chalnev, S., Zhao, C. C., Kirkby, M., & Jayasekara, M. (2025). A
Single Direction of Truth: An Observer Model's Linear Residual Probe Exposes
and Steers Contextual Hallucinations. arXiv 2507.23221.

Kantamneni, S., Engels, J., Rajamanoharan, S., Tegmark, M., & Nanda, N.
(2025). Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. arXiv
2502.16681.

Hewitt, J., & Liang, P. (2019). Designing and Interpreting Probes with Control
Tasks. *Proceedings of EMNLP-IJCNLP 2019*, 2733--2743.

Zhang, F., & Nanda, N. (2024). Towards Best Practices of Activation Patching
in Language Models: Metrics and Methods. *ICLR 2024*. arXiv 2309.16042.

Heimersheim, S., & Nanda, N. (2024). How to Use and Interpret Activation
Patching. arXiv 2404.15255.

Makelov, A., Lange, G., Geiger, A., & Nanda, N. (2024). Is This the Subspace
You Are Looking For? An Interpretability Illusion for Subspace Activation
Patching. *ICLR 2024*. arXiv 2311.17030.

Janiak, D., Binkowski, J., Sawczyn, A., Gabrys, B., Shwartz-Ziv, R., &
Kajdanowicz, T. (2025). The Illusion of Progress: Re-evaluating Hallucination
Detection in LLMs. *EMNLP 2025*. arXiv 2508.08285.

Hussain, K., & Kantarcioglu, M. (2026). PARALLAX: Separating Genuine
Hallucination Detection from Benchmark Construction Artifacts. arXiv
2605.17028.

Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023).
Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.
*NeurIPS 2023*. arXiv 2306.03341.

Kuhn, L., Gal, Y., & Farquhar, S. (2023). Semantic Uncertainty: Linguistic
Invariances for Uncertainty Estimation in Natural Language Generation. *ICLR
2023*. arXiv 2302.09664.

Manakul, P., Liusie, A., & Gales, M. (2023). SelfCheckGPT: Zero-Resource
Black-Box Hallucination Detection for Generative Large Language Models. *EMNLP
2023*. arXiv 2303.08896.

Hanley, J. A., & McNeil, B. J. (1982). The Meaning and Use of the Area Under a
Receiver Operating Characteristic (ROC) Curve. *Radiology*, 143(1), 29--36.
