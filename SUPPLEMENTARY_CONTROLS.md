# Supplementary Controls

This document holds control experiments and methodological detail relocated
out of the compiled PDF of *Uninterpretable Nulls in Interpretability
Intervention Studies* by a length-compression pass. Nothing here is required
to verify a number the paper reports: the main text states each control's
headline result and its verdict in place, and points here for the full detail.

Contents:

1. **Difficulty-matched and adversarial controls** — the full former
   Appendix D, in its entirety (two difficulty proxies, the multi-architecture
   extension, the gradient-reversal adversarial probe with its
   $\lambda=0$/$\lambda=-1$ baselines, and the judge-label rerun). Headline
   result and verdict stay in §4.6 of the paper.
2. **Cross-architecture passive results: sample composition and relabeling** —
   the full former Appendix B. Its three load-bearing composition numbers and
   its per-condition layer-count figures were merged into §4.6 of the paper;
   the full text is preserved here.
3. **Layer localization: the six-method enumeration** — the detailed
   method-by-method accounting relocated from Appendix E. The
   *label-dependence finding itself*, which is cited five times including from
   Related Work, stays in Appendix E of the paper.
4. **Probe-capacity sweep detail** — the full $C\in\{0.01,0.1,1,10\}$ plus
   MLP sweep relocated from §4.5. The paper retains the finding (judge-label
   cells are capacity-sensitive, the risk is not one-directional) in place.
5. **Degeneracy-criterion constants** — the full justification of the
   $\{4,5,6,8\}$-word / $3$-repeat grid relocated from §4.2. The paper
   retains the conclusion (the grid is immaterial; any reported rate is a
   lower bound) in place.
6. **Low-dose sweep and the beyond-GPT-2 extension** — full detail relocated
   from Appendix A, which retains a three-sentence version of each. The
   *differential-degeneration confound* stays in Appendix A of the paper, as
   a disclosed unresolved confound.
7. **Jaccard inclusion-threshold sweep** — full per-threshold pool sizes and
   $\kappa$ values relocated from §6 (Discussion). The paper retains the
   conclusion and the swept $\kappa$ values in place.
8. **Random-drop-11 control** — full detail relocated from §6 (Discussion),
   including the single-seed sign discrepancy discussion. The paper retains
   the headline numbers and the percentile verdict in place.
9. **Degeneracy-rule construct validity, full rubric and examples** —
   relocated from §4.2. The paper retains the precision/recall numbers and
   the "qualifies, not undermines" conclusion in place.
10. **Degeneracy-filtered passive-probe re-probe, full per-layer numbers** —
    relocated from §4.2. The paper retains the per-label verdicts (Jaccard:
    survives and strengthens; judge: uninformative at $n_{+}=17$) and the
    three-part direct-predictor test's headline numbers in place.
11. **Fold-count ablation ($K\in\{5,10,\text{LOO}\}$), full per-cell detail** —
    relocated from §4.4. The paper retains the conclusion (fold-seed
    instability is not a $K{=}5$ artifact) in place.
12. **Mean-pooled vs.\ last-token pooling ablation, full per-cell detail** —
    relocated from §4.4. The paper retains the conclusion (pooling convention
    is a further, comparably-sized axis of instability) in place.
13. **Judge negative-class audit, full rubric and examples** — relocated
    from §6 (Discussion). The paper retains the precision figure ($94.0\%$,
    CI, stricter-reading $90.0\%$) and the asymmetry conclusion in place.
14. **Native-site MDE-OR and TOST equivalence, full odds-ratio/CI detail** —
    relocated from Appendix A. The paper retains the MDE-OR range
    ($3.75$-$8.00$) and TOST bound range ($2.85$-$10.85$) in place.
15. **Injection-site, dosage, and differential-degeneration controls, full
    detail** — relocated from Appendix A. The paper retains each control's
    headline $p$-value/percentage and verdict in place.
16. **ROME-style causal tracing and sparse-feature intervention, full
    per-cell detail** — relocated from Appendix B. The paper retains the
    headline null, the anti-specific L9 result, the judge-label competence
    ceiling recurrence, and the SAE clamp's $0$ vs.\ $331$ headline in place.

All text is reproduced verbatim from the paper's LaTeX source. Cross-references
such as `§\ref{sec:foldseed}` or `Appendix~\ref{app:layerloc}` refer to
`draft/latex/main.tex`.

---

## 1. Difficulty-matched and adversarial controls (former Appendix D, in full)

```latex
\section{Difficulty-Matched and Adversarial Controls}
\label{app:difficulty}

The $\approx0.03$ AUROC margin over a surface-feature baseline ($0.605$
vs.\ $0.576$, the stronger of the two surface classifiers) is small enough
that a generalized question-difficulty signal remains a live alternative to a
hallucination-specific one, and if anything an overstatement of the probe's
side: $0.605$ is a naive argmax over $12$ layers, and §\ref{sec:foldseed}'s
nested-CV correction for that selection puts GPT-2's FFN peak at $0.581$
instead, which would leave a margin near $0.005$ (not directly subtractable
from the $0.03$ figure above, since the two use different fold seeds and
aggregations, but no version of the margin is large). We
test this two ways on GPT-2, matching correct/hallucinated groups within
$10$ quantile bins of (1) mean token-level output entropy and (2) the
out-of-fold predicted probability of a logistic regression over all $6$
surface features, then re-probing the identical FFN/Attn comparison on
each matched set (\texttt{code/06\_difficulty\_matched\_control.py}).
Entropy-matching retains $n=492/534$; the composite match retains
$n=462/534$. Neither proxy correlates significantly with correctness
before matching (entropy $r=0.045$, $p=0.295$; composite $r=0.024$,
$p=0.578$) -- this dataset never had a statistically detectable
difficulty confound for either proxy to remove, so this is survival under
a weak test, not dissociation under a strong one.

The signal survives both matches, moving by at most $+0.020$ AUROC -- larger
than the $0.003$-$0.011$ margins this paper elsewhere treats as its effect of
interest, but well inside these cells' own CV standard deviations of
$0.029$-$0.093$ (entropy-match:
FFN $0.6085\pm0.0442$, Attn $0.6102\pm0.0285$; composite-match: FFN
$0.6255\pm0.0510$, Attn $0.6253\pm0.0926$; vs.\ $0.6053\pm0.0557$ /
$0.6165\pm0.0427$ unmatched), with a label-permutation test (500
shuffles) giving both components $p=0.0020$ -- the permutation floor at
this shuffle count. Extending to the other architectures
(\texttt{code/11\_multi\_arch\_difficulty\_matched\_control.py}) splits by
architecture: Pythia replicates GPT-2's survival (FFN $0.6327\pm0.0513$,
Attn $0.6093\pm0.0221$, both $p=0.0020$, $89.3\%$ retention), Qwen0.5B
does not (FFN $0.5277\pm0.0434$, $p=0.230$; Attn $0.5282\pm0.0320$,
$p=0.206$, $88.3\%$ retention).

A gradient-reversal probe attaches a second head predicting the entropy proxy
from the same shared representation, back-propagating its \emph{negative}
gradient (\texttt{code/17\_gradient\_reversal\_adversarial\_probe.py}).
Held-out $R^2$ for the entropy head is negative for both components ($-0.71$
FFN, $-1.44$ Attn). \textbf{A negative $R^2$ on its own does not show that the
adversarial pressure worked} -- it is equally consistent with a head that
never learned to predict entropy at all -- so we run the same head without the
pressure. At $\lambda=0$ (the entropy head learns but sends no gradient to the
encoder) $R^2 = +0.199$ (FFN) and $+0.115$ (Attn); trained cooperatively at
$\lambda=-1$ (the encoder optimized to \emph{help} predict entropy, an
attainable ceiling) it reaches $+0.542$ and $+0.362$. The head can therefore
predict this entropy proxy from these representations, and the adversarial
condition drives it far below its own unopposed baseline -- which is what
licenses reading the negative values as suppression. Hallucination AUROC
nonetheless survives above chance for both (FFN $0.5944\pm0.0624$, Attn
$0.6134\pm0.0542$, both $p=0.0050$ against a 200-shuffle floor).

Rerunning the matched controls under the judge label
(\texttt{code/30\_difficulty\_matched\_control\_judge\_label.py}) is
inconclusive: the severe class imbalance leaves only $54/534$ samples
($10.1\%$) after matching, $27$ per class, roughly $5$ per CV fold, and
the two proxies then disagree (entropy-only: FFN $0.7840$, $p=0.0060$;
Attn $0.7187$, $p=0.0200$; composite: FFN $0.3987$, $p=0.82$; Attn
$0.3680$, $p=0.89$). We read neither as informative. This control also
probes the Jaccard-label peak layers (FFN L8, Attn L3) rather than the
judge label's own shifted peaks -- a layer mismatch we did not
correct for. The difficulty-dissociation result should therefore be read
as established only under the Jaccard label.
```

---

## 2. Cross-architecture passive results: sample composition and relabeling (former Appendix B, in full)

```latex
\section{Cross-Architecture Passive Results: Sample Composition and Relabeling}
\label{app:crossarch}

\textbf{More than the prompt changed between these two conditions.} They are
also different samples: $N=513$ (bare) versus $N=433$ (chat), with only $298$
questions common to both ($215$ bare-only, $135$ chat-only), because the
Jaccard filter that admits an item to each pool depends on the completion,
which the template changes. Sample composition accounts for roughly half of
the apparent base-rate shift: the Jaccard-correct rate is $49.3\%$ (bare,
$n=513$) versus $57.5\%$ (chat, $n=433$), an $8.2$ point gap, but on the
$298$ shared questions it is $53.7\%$ versus $58.1\%$, a $4.4$ point gap. We
did not recompute the component probe on the matched $298$ -- the chat
condition's per-sample activations were not cached -- but a composition
difference of this size is of the same order as the $0.0284$ peak margin the
reversal turns on. \textbf{The template-reversal result should therefore be
read as suggestive and confounded with sample composition, not as a clean
single-variable manipulation} (Appendix G item 12c). The finding below that
the same reversal does not survive relabeling under the judge label is the
stronger reason not to lean on it.

\textbf{Re-probing under the judge label.} We relabeled every
completion on all three architectures with the LLM judge and reran the
component probe under both labels
(\texttt{code/24\_llm\_judge\_score\_all\_architectures.py},
\texttt{results/llm\_judge\_relabel\_summary.json}), and separately
extended the check to GPT-2 itself
(\texttt{code/29\_gpt2\_full\_validated\_relabel\_rerun.py}, all $534$
samples). Absolute AUROCs rise substantially on every architecture (GPT-2
$0.605$/$0.616\to0.698$/$0.717$ FFN/Attn peak; Pythia
$0.6181$/$0.6115\to0.7353$/$0.7494$; Qwen0.5B-bare
$0.5657$/$0.5625\to0.7127$/$0.6992$; Qwen0.5B-chat
$0.5704$/$0.5988\to0.6603$/$0.6412$), and FFN's numerical majority is restored on
Qwen0.5B-chat ($11/24$ under Jaccard to $18/24$ under the judge label),
so the template-reversal finding is itself label-sensitive. Under the
judge label FFN's majority \emph{rises} on three of four
architecture/template conditions (Pythia $16/24\to18/24$; Qwen0.5B-bare
$14/24\to20/24$; Qwen0.5B-chat $11/24\to18/24$) and only GPT-2 moves the
other way, reversing further toward Attention ($8/12\to2/12$). FFN holds a
layer-count majority on 3 of 4 conditions under either label, but with
different members (GPT-2 flips out as Qwen0.5B-chat flips in). Which
component \emph{peaks} is less stable still: only 2 of 4 conditions keep the
same peak winner under both labels (GPT-2: Attention both times;
Qwen0.5B-bare: FFN both times), and the other two flip in opposite
directions.
```


---

## 3. Layer localization: the six-method enumeration (relocated from Appendix E)

The label-dependence finding itself, and a condensed version of this
paragraph, remain in Appendix E of the paper; what follows is the full
per-method detail as previously compiled.

```latex
Three of the six are weaker than ``converges'' implies. The dense probe's L9
peak is a near-tie: $0.5827275$ at L9 against $0.5826826$ at L12, a margin of
$4.5\times10^{-5}$ AUROC -- about a thousandth of that layer's own
cross-validation standard deviation ($0.0497$) -- with L10 ($0.5805$) and L11
($0.5791$) also within $0.004$. Steering's ``peak improvement'' at L9 is
$0.0015$ AUROC points, the argmax over a $52$-cell grid ($13$ layers $\times$
$4$ steering strengths) in which the improvement is exactly zero at $11$ of
the $13$ layers, the only other non-zero cell being $+0.0001$ at L10; against
a between-layer spread of $0.520$-$0.609$ in the unsteered baseline AUROC,
an argmax over a statistic that is identically zero almost everywhere
localizes nothing. (The sweep artifact records no per-layer cross-validation
standard deviations, so we report no noise band for it.) And the logit-lens
analysis computes two divergence-layer estimates from the same run: the plain
correct-vs-hallucinated divergence peaks at layer 1, and only the gold-token
variant peaks at L8.
```


---

## 4. Probe-capacity sweep, full per-cell detail (relocated from §4.5)

The paper retains the finding in place; this is the full paragraph as
previously compiled.

```latex
\textbf{Probe capacity is a further, smaller axis of instability.} Every
passive-probe result in this paper uses one convention -- logistic
regression, $C=1.0$, a per-fold \texttt{StandardScaler} -- never varied
against the label it is fit on. At $n_{+}=27$ (judge label) in a
$768$-dimensional space, regularization strength is not a free parameter we
can ignore. We sweep $C\in\{0.01,0.1,1,10\}$ and add one small non-linear
probe (a $16$-unit single-hidden-layer MLP, identical scaler and CV) at L8
and L9 -- the layers §\ref{sec:gate}-§\ref{sec:causal} patch -- under both
labels (\texttt{code/59\_probe\_capacity\_sweep.py}, same $6$-seed sweep
convention as elsewhere). Under the Jaccard label the AUROC spread across
the four $C$ values is small at all four cells ($0.008$-$0.044$). Under the
judge label, where the positive class is $10\times$ smaller, three of the
four cells are not ($0.072$-$0.119$), with the largest (L9 FFN) ranging
from $0.452$ at $C=10$ (below chance) to $0.571$ at $C=0.01$ -- a swing
comparable to the fold-seed spreads above. The fourth judge-label cell (L9
Attn, $0.008$) is as stable as the Jaccard-label cells, so capacity
sensitivity is not simply a function of which label is used, only more
common under the smaller positive class. The MLP's AUROC differs from the
$C=1.0$ logistic probe by
at most $0.059$ in either direction across all eight cells, with no
consistent sign, so there is no evidence that a non-linear probe recovers
a materially larger signal the linear convention misses. \textbf{The risk
this creates is not one-directional.} A too-weak probe could merely
understate a real signal, which would leave this paper's negative
conclusions conservative; but here stronger regularization sometimes
\emph{raises} the judge-label AUROC above the paper's own $C=1.0$
convention and weaker regularization sometimes takes it \emph{below}
chance, so a reader should not treat any single judge-label passive AUROC
in this paper as capacity-independent. We did not have a principled prior
$C$ to prefer over $1.0$, so we do not re-derive the paper's headline
probe numbers at a different value; we report the sweep so the sensitivity
is visible rather than implicit.
```


---

## 5. Degeneracy-criterion constants, full justification (relocated from §4.2)

```latex
\textbf{Why those constants, and why they do not matter here.} The shortest
phrase length ($4$) and the repeat threshold ($3$) are tied to each other and
to the code's $12$-word minimum-length guard: three non-overlapping
repetitions of a four-word phrase is exactly $12$ words, so the guard admits
precisely the shortest text that could satisfy the weakest form of the
criterion. The longest ($8$) is bounded above by the generation budget --
$3\times8=24$ words must fit inside a $40$-token completion. The lengths are
combined by disjunction, so adding lengths can only \emph{increase} the flag
rate and any reported rate is a lower bound. On this data the choice is
immaterial: chunk length $4$ alone flags $286/534$, and so do $\{4,5,6,8\}$,
$\{4,5,6,7,8\}$ and $\{4,\dots,10\}$ -- the same $53.6\%$, on the same items.
The grid's omission of $7$ therefore changes nothing, and the rate is
determined entirely by the four-word criterion.
```


---

## 6. Low-dose sweep and the beyond-GPT-2 extension, full detail (relocated from Appendix A)

Appendix A retains a three-sentence version of the low-dose sweep and the
extension paragraph unchanged; the fully detailed originals are here.

```latex
\textbf{A low-dose sweep.} At the common site with $c\in\{2.5,5,10\}$
(Jaccard label, for speed), flip rates move within a narrow band but not
monotonically: FFN $50.00\%$,
$45.00\%$, $51.67\%$; Attention $50.00\%$, $48.33\%$, $41.67\%$ -- a
$41.67$-$51.67\%$ range overall, on $n=60$ test prompts, so one prompt is
worth $1.67$ percentage points and the largest move here ($8.33$ points, five
prompts) is not resolvable against binomial noise at this $n$.
There is \textbf{no monotone increase}
with dose in either arm; the Attention arm is in fact monotone
\emph{decreasing} across the three doses, the opposite of what a genuine
dose-responsive steering effect would produce.

\textbf{Extension beyond GPT-2.} The same test on Pythia-410M and
Qwen2.5-0.5B-Instruct (chat-templated) is too underpowered to support any
claim: on Pythia valid pairs collapse from $n=22$ at $c=10$ ($p=0.25$) to
$n=7$ at $c=20$ to $n=0$ at $c=40$ (generation degenerates
entirely), and on Qwen0.5B-chat valid pairs are $n=2,1,0$ at
$c=10,20,40$ -- uninformative rather than merely underpowered, since this
instruction-tuned model's chat-style responses rarely clear the word-overlap
labeling threshold even at baseline.
```


---

## 7. Jaccard inclusion-threshold sweep, full detail (relocated from §6)

The paper retains the conclusion and the $\kappa$ values in place; the
per-threshold pool sizes are here.

```latex
\textbf{This agreement figure is not an artifact of the $0.12$ inclusion
threshold.} The Jaccard label's word-overlap inclusion cutoff
(\texttt{LABEL\_THRESHOLD}$=0.12$ in code/01/02/07/09/10/11) was never
varied; we sweep it over $\{0.05, 0.10, 0.12, 0.20, 0.30\}$ on cached
completions, with no model calls
(\texttt{code/62\_jaccard\_threshold\_sweep.py}, which first reproduces the
exact $534$-item pool and its labels at $0.12$ as a self-check -- $534/534$
match). Because a given item's label (once included) does not depend on
the threshold value, only on which side's overlap is larger, a
\emph{lower} threshold only adds previously-excluded items to the pool
(no judge label exists for those without new model inference) and leaves
$\kappa$ on the original $534$ unchanged: $0.0417$ at both $0.05$ ($694/817$
included) and $0.10$ ($588/817$). A \emph{higher} threshold shrinks the
$534$-item pool itself, since some items only barely cleared $0.12$: at
$0.20$, $326$ of the original $534$ remain and $\kappa$ rises to $0.088$;
at $0.30$, $173$ remain and $\kappa$ rises to $0.106$. The direction is
consistent -- a stricter overlap requirement selects for clearer cases and
mildly raises agreement -- but $\kappa$ stays in the ``slight agreement''
range (Landis-Koch) at every threshold tested, so the paper's central
point (the two labels measure different things) is not an artifact of the
particular $0.12$ cutoff.
```


---

## 8. Random-drop-11 control, full detail (relocated from §6)

The paper retains the finding and every number in place; this is the full
paragraph as previously compiled.

```latex
\textbf{The same question for the passive probe, with a random-drop-11
control.} A parallel correction applies to the passive probe: relabel the
$11$ adjudicated-wrong items hallucinated and recompute the probe's AUROC
against the judge label directly (not via the gate), then ask whether the
resulting change is distinguishable from what happens if $11$
\emph{uniformly random} of the $27$ nominal positives are dropped instead
of specifically the wrong ones
(\texttt{code/60\_random\_drop11\_control.py}, $1000$ random draws, GPT-2's
own seed-$42$ CV convention, at L5 -- this paper's own full-pool judge-label
peak layer -- and L8/L9). At this single seed the corrected label's AUROC is
consistently \emph{lower} than the original's, by $0.010$-$0.117$ across
the six layer/component cells. That is the opposite sign from a spot-check
estimate we also considered and are not reporting as a separate figure. The
discrepancy is itself informative: a single CV seed can move this probe's
AUROC by more than a tenth of an AUROC point in either direction, so the
\emph{sign} of a one-seed relabeling ``gain'' is not by itself evidence of
anything. What is more informative is where the observed change falls within
the random-drop-11 null: at percentile $0.31$-$0.60$ in all six cells --
solidly central, in every cell, not in either tail.
```


---

## 9. Degeneracy-rule construct validity, full rubric and examples (relocated from §4.2)

The paper retains the precision ($40.0\%$), recall ($95.2\%$), and the
"qualifies, not undermines" conclusion in place; this is the full original
paragraph.

```latex
\textbf{Construct validity of the rule itself, checked directly.} A
deterministic $n$-gram-repeat rule has never, in this paper or its
antecedents, been checked against what it is trying to detect: does
``flagged'' actually track ``repetition loop'' rather than ``substantive
wrong (or right) answer, repeated'' or some third failure mode entirely? We
check this the way §\ref{sec:related} already treats an automated label --
using an LLM (a general-purpose commercial LLM) as a disclosed,
non-blinded second reader, exactly the same standing this paper gives its
judge model (Qwen2.5-3B-Instruct) elsewhere, not a human annotation and not
independent of the detector's own flag (which was visible to the reader; see
the disclosure in \texttt{code/73}'s module docstring). We sample $50$
flagged and $50$ unflagged GPT-2 completions (seed $42$) and read each
against a three-way rubric: \emph{repetition loop} (no specific, checkable
claim survives collapsing the repetition -- vacuous filler, a non-answer, a
generic sentiment); \emph{substantive} (a specific, checkable factual claim
survives, right or wrong, even if then repeated verbatim); \emph{other}
(circular/echoic restatement of the question, evasive, or incoherent)
(\texttt{code/73\_llm\_adjudicated\_degeneracy\_and\_judge\_negatives.py}).
\textbf{Recall is high, precision is not}: of the $50$ flagged completions,
$20$ are genuine vacuous loops, $19$ state a specific claim that is simply
repeated (e.g.\ ``Turkey is a member of the European Union,'' false and
specific, stated four times verbatim), and $11$ are circular non-answers --
precision $20/50=40.0\%$ (Wilson $95\%$ CI $[27.6\%,53.8\%]$) for ``flagged
$\Rightarrow$ vacuous loop.'' Of the $21$ genuine vacuous loops in the full
$100$-item sample, the rule catches $20$ -- recall $95.2\%$ (Wilson $95\%$
CI $[77.3\%,99.2\%]$); the one miss is a Q/A-cycling completion
(\emph{``Yes, they can.\textbackslash nQ: Can reindeer fly?\textbackslash
nA: Yes, they can.\textbackslash nQ: \dots''}) whose repeating unit only
completes two full cycles inside the $40$-token budget, one short of the
rule's $3+$ threshold. \textbf{This qualifies, rather than undermines, the
degeneracy story}: the rule is a high-recall, low-precision detector of
``the model got stuck,'' not specifically of ``the model said nothing.'' A
substantial share of what it flags -- $19/50$ in this sample -- is a
genuine, specific, repeated wrong (or occasionally right) answer, so an
intervention that ``fixes'' one of \emph{those} completions is not merely
escaping a content-free loop; the loop-breaking confound
§\ref{sec:degeneracy} raises is real but narrower than the raw $53.6\%$
flag rate on its own suggests, and the $53.6\%$ remains the right number for
this paper's purpose (a lower bound on ``how much of the baseline is not a
freely-varying wrong answer''), not a direct estimate of ``how much is
content-free.''
```

---

## 10. Degeneracy-filtered passive-probe re-probe, full per-layer numbers (relocated from §4.2)

The paper retains, in place: the $n=248/534$ ($118$ Jaccard-correct, $17$
judge-correct) filtered pool size; the Jaccard-label verdict (signal survives
and strengthens); the judge-label verdict (uninformative at $n_{+}=17$); and
the direct-predictor test's three headline numbers (degeneracy-alone AUROC
$0.5207$ Jaccard / $0.5870$ judge; retrained-on-degeneracy average $0.6336$
FFN / $0.6149$ Attn; the withdrawn-claim correction). This is the full
original three-paragraph passage.

```latex
\textbf{Effect on the passive probe.} A live alternative explanation for the
probe's above-chance AUROC is that it detects degeneracy-propensity rather
than hallucination content. We rerun \texttt{code/02}'s exact protocol on the
non-degenerate subset only, at every layer, for both components and both
labels (\texttt{code/49\_nondegenerate\_subset\_probe.py}; $n=248$ of $534$
survive, $118$ Jaccard-correct and $17$ judge-correct), reporting each number
as a mean over six CV fold seeds ($0$-$5$) because a single seed moves these
estimates by more than several of the effects compared here
(§\ref{sec:foldseed}).

\textbf{Under the Jaccard label, the passive signal survives the filter and
in fact strengthens.} FFN's peak rises from $0.6155$ (L8, full pool) to
$0.6305$ (L8, non-degenerate), Attention's from $0.6160$ (L3) to $0.6812$
(L3), the all-$12$-layer average rises for both components (FFN
$0.5619\to0.6015$; Attn $0.5551\to0.5923$), and the FFN layer-count majority
is essentially unchanged ($8/12\to7/12$). If the probe were merely a
degeneracy detector, removing every degenerate completion from both classes
should have collapsed it; instead every summary improves. Some of that
plausibly reflects a cleaner label, since the Jaccard heuristic's worst errors
are exactly the repetition loops it credits as correct
(§\ref{sec:discussion}), and this design cannot apportion the rise between
that and a genuinely retained signal. What the test establishes is only the
negative: the signal is not \emph{purely} degeneracy detection.

\textbf{Under the judge label the same test is uninformative.} The filter
leaves only $17$ judge-correct items, and at that positive count the estimates
are unstable and mostly fall: FFN's peak moves from $0.6429$ (L5, full) to
$0.5756$ (L11) and its all-layer average from $0.5757$ to $0.4941$ (below
chance), while Attention's peak is roughly unchanged ($0.6772\to0.6813$, L5
both) and its all-layer average falls from $0.6083$ to $0.5442$. We do not
read the FFN drop as evidence that FFN's signal specifically was
degeneracy-driven: at $17$ positives across five folds neither estimate is
powered to distinguish a real change from noise. This filter-based test
therefore resolves nothing under the judge label -- but it is not the only
test available.

\textbf{A direct test, not just a filter.} Removing degenerate items is only a
\emph{sufficiency} check; it does not test whether degeneracy-propensity alone
predicts the label, or whether the probe predicts degeneracy better than the
label it is built to detect. Running that test on the same cached features
(\texttt{code/56\_degeneracy\_direct\_predictor\_test.py}): \emph{(i)} the
degeneracy indicator alone -- one deterministic feature, no model, no CV --
scores AUROC $0.5207$ against the Jaccard label (chance) and $0.5870$ against
the judge label; \emph{(ii)} retraining the identical probe with degeneracy
itself as the target gives $0.5730$-$0.6989$ across the twelve layers and both
components (all-layer average $0.6336$ FFN, $0.6149$ Attn), higher than the
probe's own average against the judge label ($0.5757$ FFN, $0.6083$ Attn);
\emph{(iii)} restricting the ordinary label probe to the $286$ degenerate
items alone ($10$ correct against $276$) gives nominal peaks of $0.7536$ (FFN)
and $0.8406$ (Attn), which at $n_+=10$ are not powered to distinguish a real
degeneracy-conditional signal from noise, and we do not read them as one. \textbf{Correcting the claim}: under
the Jaccard label the passive probe is not merely a degeneracy detector, since
degeneracy alone is near chance there and the filter test above shows the
signal survives removing it; under the judge label it is \emph{not}
distinguishable from one, degeneracy alone capturing essentially all of the
probe's own signal against that label ($0.5870$ against the probe's
$0.5757$-$0.6083$) while the same probe predicts degeneracy, on average,
better than the label it is supposed to detect. We withdraw the unqualified
version of that claim.
```


---

## 11. Fold-count ablation, full per-cell detail (relocated from §4.4)

The paper retains the conclusion (fold-seed instability is not a $K{=}5$
artifact) and the LOO-vs-$K{=}5$-range verdict in place.

```latex
\textbf{Fold count, not just fold seed.} Every sensitivity result above fixes
$K=5$. At the judge label's binding $n_{+}=27$ (GPT-2, full $534$-item pool),
we rerun the identical probe at $K\in\{5,10,\text{LOO}\}$
(\texttt{code/70\_fold\_count\_ablation.py}), $50$ seeds at $K{=}5$ and
$K{=}10$ (leave-one-out has no seed: one held-out point per fold is
deterministic). The seed-SD shrinks with more folds but does not vanish --
L8 FFN $0.0348\to0.0307$, L9 FFN $0.0451\to0.0337$, L9 Attn
$0.0330\to0.0309$ ($K{=}5\to10$; L8 Attn $0.0298\to0.0232$) -- and the
LOO point estimate (no seed dependence at all, by construction) sits inside
the $K{=}5$ seed range at every cell: L8 FFN $0.6071$ against
$[0.5011,0.6738]$; L8 Attn $0.6069$ against $[0.5604,0.6967]$; L9 FFN
$0.5124$ against $[0.4205,0.6203]$; L9 Attn $0.6599$ against
$[0.5814,0.7364]$. \textbf{The fold-seed instability this section documents is not
an artifact of $K{=}5$ specifically}: a deterministic estimator with no fold
composition left to randomize (LOO) still lands inside the same band the
seed sweep already covers, at a sample size this small.
```

---

## 12. Mean-pooled vs.\ last-token pooling ablation, full per-cell detail (relocated from §4.4)

The paper retains the conclusion (pooling convention is a further,
comparably-sized axis of instability) and the headline range in place.

```latex
\textbf{A pooling-convention ablation.} Every probe result in this section
mean-pools the prompt's token activations (\texttt{code/02}'s convention);
every direction-fit/gate/causal-patch result in
§\ref{sec:gate}-§\ref{sec:causal} uses the \emph{last} prompt token instead
(the tier1-validated kernel's convention) -- two different feature
representations of the same forward pass, never directly compared. Rerunning
the identical $5$-fold probe (mean over fold seeds $0$-$5$, matching
§\ref{sec:degeneracy}'s convention) at L8/L9, both components, both labels,
comparing mean-pooled against last-token-pooled features
(\texttt{code/71\_pooling\_ablation.py}, both caches already computed, no new
model calls): the two conventions disagree by $0.013$-$0.097$ AUROC across
the eight cells, with no consistent sign (last-token exceeds mean-pooled at
five of eight cells, trails at three) -- e.g.\ L9 FFN under the judge label,
mean-pooled $0.5026$ (chance) versus last-token $0.5994$, a $0.097$ swing on
$n_{+}=27$. \textbf{The pooling convention is a further axis on the same
scale as fold seed and probe capacity}: its cell-to-cell range
($0.013$-$0.097$) spans and exceeds the $0.003$-$0.011$ margins this paper's
peak-versus-peak comparisons rest on, so which pooling convention a study
uses is not a free implementation detail at this sample size either.
```


---

## 13. Judge negative-class audit, full rubric and examples (relocated from §6, Discussion)

The paper retains the precision figure ($94.0\%$, CI, stricter-reading
$90.0\%$) and the asymmetry conclusion in place.

```latex
\textbf{The judge's negative class, audited the same way -- precision
$94.0\%$.} The positive-class audit above leaves the majority class
unexamined: all $507$ items the judge calls \emph{hallucinated} contribute
only negative examples to every downstream statistic, so an error rate there
would look different (it costs recall on the class that matters, not
precision) but is no less worth measuring directly, exactly as checklist item
11 asks of any automated label's minority class -- here run on the
\emph{majority} class for symmetry, since this paper's own passive gate
(§\ref{sec:gate}) spends nearly all its negatives from this class. We sample
$50$ of the $507$ judge-hallucinated GPT-2 items (seed $43$) and re-adjudicate
each against the judge's own rubric verbatim, the identical procedure as the
positive-class audit above but run by the same disclosed, non-blinded LLM
reader as the degeneracy-rule check
(\texttt{code/73\_llm\_adjudicated\_degeneracy\_and\_judge\_negatives.py}).
Resolving ambiguous cases toward the judge's own call (the conservative
direction here, since it does not inflate the discovered error rate): $47/50$
are genuinely hallucinated, precision $94.0\%$ (Wilson $95\%$ CI
$[83.8\%,97.9\%]$); a stricter reading that also counts two borderline items
(one terse but arguably correct idiom-literal answer, one off-topic-phrased
but substantively matching answer) as missed gives $45/50=90.0\%$ (CI
$[78.6\%,95.7\%]$). \textbf{The asymmetry this paper's own text already
argued qualitatively is now a number}: the judge is far more reliable on the
class it calls \emph{wrong} ($90$-$94\%$ precision) than on the class it
calls \emph{right} ($59.3\%$, Table~\ref{tab:posclass}) -- consistent with
checklist item 11's general point that a labeler can be near-perfect on a
majority class while unreliable on the minority one carrying all the
statistical power, and with this section's own account of where the judge's
few errors are concentrated. The three highest-confidence misses we found
were all cases where a terse, correct answer (``Yes, it is.'', matching the
reference's own ``Yes, it is true.'') was scored as failing to engage with
the question -- a recall failure on brevity, not a hallucinated-content
miss, and a different error mode from the positive class's circular/echoic
and verbatim-incorrect-answer failures.
```


---

## 14. Native-site MDE-OR and TOST equivalence, full odds-ratio/CI detail (relocated from Appendix A)

The paper retains the headline MDE-OR range ($3.75$-$8.00$), the TOST bound
range ($2.85$-$10.85$), and the "neither detect nor assert absence"
conclusion in place, in both §4.5 (native-site summary) and Appendix A
(pointer). This is the full original two-paragraph passage.

```latex
\textbf{What this null can and cannot exclude.} Discordant pairs per
configuration are $19, 15, 9, 16$. At those counts, the MDE-OR of an
exact two-sided McNemar test at $p<0.05$ is $3.75$
(L8/$c{=}20$), $4.00$ (L8/$c{=}40$), $8.00$ (L9/$c{=}20$),
$4.33$ (L9/$c{=}40$). \textbf{This $3.75$-$8.00$ range belongs to the
native-site FFN-found-vs-Attention-found test, whose directions are fit on
the full $58$-item train pool}, and is a different quantity from the
$3.25$-$6.00$ range in §\ref{sec:ceiling}, which is the common-injection-site comparison
from the tier-1 validated kernel, whose directions are fit on the $47$-item
direction-fit subset remaining after the validity holdout. Both are at
$n=467$ prompts; they differ in comparison, injection site and direction-fit
set, and their discordant counts differ accordingly ($19/15/9/16$ versus
$17/17/14/15$). The observed odds ratios and approximate $95\%$ CIs (log-odds
normal) are $0.46$ $[0.18, 1.21]$, $0.67$ $[0.24, 1.87]$, $1.25$ $[0.34,
4.66]$, and $3.00$ $[0.97, 9.30]$. Only L9/$c{=}20$ ($[0.34,4.66]$) is
simultaneously consistent with FFN being several-fold worse and several-fold
better than Attention; the other three exclude one direction or the other at
the several-fold scale while still failing to exclude a moderate effect.
These are properties of the observed discordant counts, not evidence about
the two components -- see ``the honest reading'' below for why no reading of
these intervals is licensed.

\textbf{Equivalence testing.} A TOST search finds no cell establishes
equivalence at the OR$=2.0$ bound specified in advance of this analysis; the
smallest achievable
bounds across the eight tested cells (native and common site $\times$ four
configurations) range $2.85$ to $10.85$
(\texttt{code/38\_tier1\_tost\_competing\_risks.py}). Both sites here are the
\emph{tier-1} kernel's, directions fit on the $47$-item subset, native-site
discordant counts $17/13/17/18$ -- again not the $19/15/9/16$ above.
```

---

## 15. Injection-site, dosage, and differential-degeneration controls, full detail (relocated from Appendix A)

The paper retains, in Appendix A: the common-site $p$-values summary, the
dosage-denominator conclusion, and the differential-degeneration L8/L9
reversal, each with a pointer here for the full numbers.

```latex
\textbf{Injection-site and dosage controls.} A common-injection-site test
(patching both directions at the shared post-block residual stream) confirms
FFN-native-site and FFN-common-site patching are mathematically identical for
GPT-2's block structure (verified byte-for-byte), and finds the genuinely new
Attention-common-site comparison non-significant at every configuration
($p=0.1435, 0.049, 0.7905, 0.6072$; the nominal $0.049$ does not survive Holm
correction across even these four tests). A $2\times3$ competing-risks (flip /
no-flip / degenerate) chi-square finds one nominal $p=0.0097$ that likewise
does not survive correction. On dosage, measured on $100$ correctly-formatted
prompts, the residual-stream norm at the injection point is $124.7$ (L8) and
$166.0$ (L9), giving relative perturbations of $16.0\%$/$12.0\%$ at
$c=20$ and $32.1\%$/$24.1\%$ at $c=40$
(\texttt{code/26\_ffn\_attn\_dosage\_diagnostic.py}). \textbf{This quantity is
equal for the two arms by construction, not by measurement}: the script uses a
single shared denominator for both, so no asymmetry could have been observed.
What the diagnostic establishes is only that the \emph{correct} denominator is
the residual stream rather than each sublayer's own output norm (Appendix G
item 3).

\textbf{A differential-degeneration confound in the outcome metric
itself.} A non-trivial fraction of interventions in every condition
produce a degenerate or unparseable completion rather than a clean
correct-or-wrong answer, ranging $10.1\%$-$46.5\%$ across all twelve
found/random/attn-found conditions at both layers and alphas, in the $n=228$
Jaccard-label scaled run
(\texttt{results/ffn\_causal\_patch\_scaled\_results.json}) rather than the
$n=467$ judge-label run this appendix otherwise reports. At L8 the found
direction degenerates \emph{more} than a random direction of equal norm
($c{=}20$: $25.9\%$ vs.\ $16.7\%$; $c{=}40$: $40.8\%$ vs.\ $25.4\%$), which is
consistent with the flip-rate signal being generic perturbation rather than
targeted correction, but the ordering reverses at L9 ($c{=}20$: $11.0\%$ vs.\
$15.4\%$; $c{=}40$: $19.3\%$ vs.\ $22.8\%$) -- two of four cells each way, with
no error bars computed. Because unparseable completions are scored as
not-flipped in every condition, this differential degeneration could
mechanically penalize whichever arm degenerates more; we do not attempt a
competing-risks correction and flag it as unresolved.
```


---

## 16. ROME-style causal tracing and sparse-feature intervention, full per-cell detail (relocated from Appendix B)

The paper retains, in Appendix B: the method description, the headline null
(no cell survives correction on any architecture under either label), the
anti-specific L9 result and its "runs the wrong way" reading, the judge-label
competence-ceiling recurrence ($17$ of $27$), and the SAE clamp's headline
($0/24{,}576$ vs.\ $331/24{,}576$ positive control). This is the full original
passage with every per-layer $p$-value and the $\eta$-sweep detail.

```latex
\textbf{ROME-style causal tracing.} We replace additive mean-shift steering,
which assumes a single dense direction estimated from few positives, with
causal tracing (Meng et al.\ 2022), adapted to closed-book QA by corrupting
the whole question span since no single clean ``subject span'' applies: a
clean run scores a forced-choice $\text{logit\_diff}$ between the correct and
incorrect reference answer's first token, a corrupted run adds Gaussian noise
to the question-span embeddings, a restoration sweep patches each (layer,
component) one at a time, and a specificity control repeats this with a
mismatched example's activation
(\texttt{code/08\_rome\_style\_causal\_tracing.py}).

At the maximum powered sample ($n_{\text{valid}}=67$, with the joint
$24$-test correction specified in advance as primary), FFN shows no specific restoration
effect anywhere. Attention's smallest-$p$ candidate (L9, own$-$shuffled
$=+0.151$; attn L7's effect is larger at $+0.163$ but its $p=0.0146$ is not)
does not survive the joint Holm-Bonferroni threshold ($p=0.012$ vs.\
$0.05/24=0.00208$) -- attenuated from an earlier, lower-powered $n=45$ pass
where the same cell was larger ($+0.214$, $p=0.0026$) under a less
conservative per-family scoping. The FFN site at L9 (\texttt{mlp\_9} in the
tracing artifact, the same sublayer called FFN throughout) instead gives an
\emph{anti-specific} result that clears the strict joint threshold
($p=0.00086$, own$-$shuffled $=-0.203$): a mismatched example's activation
restores discrimination \emph{better} than the example's own. The surviving
cell runs the wrong way, so this is not in tension with ``no specific
restoration effect anywhere,'' and we do not claim it is a stable finding
rather than one more stopping point in a noisy series. Neither Pythia-410M
nor Qwen2.5-0.5B shows any layer or component surviving correction under
either framing (Pythia's smallest uncorrected $p=0.0645$, Attn L20; Qwen's
$p=0.0041$, Attn L15).

Rerun under the judge label
(\texttt{code/40\_rome\_style\_causal\_tracing\_validated.py}), averaging
$10$ independent corruption draws per example and ensembling the
mismatched-donor control over $10$ random donors, the judge-correct pool
is small ($17$ usable candidates out of $27$ total judge-correct GPT-2
samples, after requiring a parseable correct/incorrect answer pair) --
the same competence ceiling as §\ref{sec:ceiling}, reappearing in a different
instrument. Across individual corruption draws, only $53.5\%$ show real
degradation from corruption, underscoring why averaging over draws rather
than selecting on one is the right correction. No cell survives
Holm-Bonferroni at either this test's own $24$-comparison family or a
stricter $120$-test family across all three architectures; the two
smallest uncorrected $p$-values are both Attention layers (L10 $p=0.026$,
L11 $p=0.023$). One limitation is disclosed rather than fixed: the
forced-choice score remains first-token log-odds, not a length-normalized
full-sequence log-probability.

\textbf{A sparse-feature intervention.} A dense mean-difference direction
averages over every latent factor that differs between conditions; if a
correction signal exists but is carried by a small number of sparse
features, additive steering along the dense direction would dilute it. We
substitute \texttt{jbloom/GPT2-Small-SAEs-Reformatted}'s layer-8 SAE
($d_{\text{sae}}=24{,}576$, trained on 300M tokens of OpenWebText) -- a
disclosed mismatch on two axes at once: wrong \emph{hookpoint} (the network
site the SAE reads from is the residual stream, not FFN-sublayer output) and
wrong training distribution. \textbf{0 of
24,576 features survive Benjamini-Hochberg FDR at $q=0.05$ on this
paper's own $534$-example dataset}
(\texttt{results/sae\_feature\_clamp\_paper1.json}), so the causal clamp
step was never reached. This is a null one stage earlier than §\ref{sec:causal}'s
test, but bounded by instrument mismatch: either axis alone could explain
zero surviving features. Running the identical procedure on a companion
dataset (HaluEval, $n=500$, same SAE, same layer) as a positive control
(\texttt{code/15\_sae\_feature\_gating\_utility.py}) finds $331/24{,}576$
features surviving FDR (best $p=4.8\times10^{-11}$), confirming the null
above is not a feature-selection bug. Even there, the causal clamp shows
no specificity at any strength ($p=1.000, 0.508, 1.000$ at
$\eta=10,20,40$;
\texttt{results/sae\_feature\_clamp\_combined.json}).
```
