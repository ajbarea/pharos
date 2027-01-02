---
description: Showing the model up to eight solved examples in the prompt did not teach it the rule. Eight examples did no better than none.
---

# 5. In-context learning does not close the gap

Showing the model up to eight solved examples in the prompt did not teach it the rule. Eight examples did no better than none.

`scripts/measure_rule_learnability.py`, `results/learnability.json`

The design's premise is that a fleet learns analytic craft from an analyst's
accept, revise, and reject decisions. Withholding the rule and supplying labelled
examples instead is the cheap form of that question.

**600 evaluation tasks per condition**, one pass each, `qwen2.5:7b-instruct`.

| Condition | Shots | Precision | Recall | F1 | Accuracy | 95% interval | Unparsed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot floor | 0 | 0.368 | 0.899 | 0.522 | 0.482 | [0.441, 0.523] | 4 |
| Labelled examples | 2 | 0.365 | 0.978 | 0.532 | **0.433** | [0.392, 0.476] | 41 |
| Labelled examples | 4 | 0.357 | 0.984 | 0.524 | 0.436 | [0.396, 0.476] | 10 |
| Labelled examples | 8 | 0.380 | 1.000 | 0.550 | 0.485 | [0.444, 0.527] | 4 |
| **Rule stated, checklist prompt (ceiling)** | n/a | **1.000** | **1.000** | **1.000** | **1.000** | | |

**Examples close none of the gap to the ceiling**, and no condition comes near its own
majority-class accuracy, which sits at 0.685. The floor is not close: the best
condition is 0.20 below it, and on the corrected corpus **every** condition now sits
below the majority floor rather than merely short of the ceiling. Every row is marked
unquotable by `pharos.validity` for exactly that reason, which is the correct reading:
none of these numbers is evidence of capability.

**Eight shots against zero is +0.003, which is the finding.** Their intervals overlap
almost completely, [0.444, 0.527] against [0.441, 0.523]. This is the third
independent measurement of that comparison and the second on which the lift is
absent; the one run that showed a lift was measured on the pre-fix corpus and is
discussed in [5b](#5b-the-intervals-above-understate-the-uncertainty-measured-by-replication).

**Two shots looks *worse* than none, and we decline the comparison anyway.** The gap
runs the opposite way to what a reader expects, 0.433 against 0.482, and it is the
closest any pair here comes to separating, at 0.049 against overlapping intervals.

That comparison has now returned three different verdicts across three runs, and the
reason to decline it is measured rather than argued. One run separated it by a margin
of 0.0013: the pair cleared its own criterion by roughly a thousandth. Another put
the gap at 0.0551 against a half-width of 0.0576 and the criterion returned *false*.
This one does not separate at all. A test whose verdict flips on a quantity far
smaller than the measurement's own run-to-run variation is not testing anything, and
"do two examples hurt" has changed sign twice on data differing only by which
afternoon it was collected and which corpus generator produced it.

We therefore report the direction and decline the difference, which is what the earlier
run's arithmetic said and what this run's replication says for a better reason.

That distinction is worth spelling out because two criteria disagree on this pair and
only one of them is right. Neither interval covers the other's point, which is what
`uncertainty.resolves` tests, and on that basis an earlier draft of this section
claimed the comparison as resolved. But "do two conditions differ" is a question about
an interval on their *difference*, and that interval is wider than either input.
`uncertainty.resolves_difference` applies the correct rule and returns false here.
The weaker test was mislabelled "conservative" in its own docstring; it is the
permissive one, and it has been corrected.

What the other columns show is a coherent mechanism for the direction, whether or not
the size is resolved. Recall climbs from 0.899 at zero shots to **exactly 1.000** at
eight, while precision barely moves (0.368 to 0.380) so the examples are not
teaching the rule. They are teaching the model to escalate more: false positives rise
from 290 to 307 while false negatives fall from 19 to 0. That is the same
over-escalation
[finding 3b](03b-over-escalation.md) found in every
model tested, and supplying examples does not repair it.

??? warning "Corrected 2026-08-06: read the confusion matrix, not the recall"
    This paragraph previously said the model "escalates every single task" at eight
    shots, and called that "a classifier that answers SIGNIFICANT to everything". The
    artifact says otherwise: at eight shots the matrix is 188 true positives, 307 false
    positives and **101 true negatives**. A hundred and one tasks were answered ROUTINE.

    Recall of exactly 1.000 means every *positive* was escalated, not that every task
    was. Reading a saturated recall as universal escalation is the specific misreading
    the validity module exists to flag, and
    [the health table](measurement-health.md) records it correctly for this row: the
    eight-shot entry carries the "recall 1.000 while false positives exceed true
    positives" concern and *not* the "every prediction was positive" concern that a
    genuinely degenerate run would carry. The prose was contradicted by a generated
    [claim table](test-sizes.md).

    The same sentence also said precision "falls from 0.368 to 0.380", which is a rise
    described as a fall. The direction of the argument survives either way, because it
    never rested on precision moving: it rests on where the errors go.

No other pair separates under the difference test. Four, eight, and zero shots are
indistinguishable from each other at this size.

## 5b. The intervals above understate the uncertainty, measured by replication

This measurement has now been run twice, end to end, and the two runs disagree by more
than the intervals allow. That is a fact about every model-backed number in this
document, not just this one, so it is recorded here where the evidence is.

??? danger "Withdrawn 2026-08-02, hours after publication. The comparison is confounded."
    This section originally asserted that the two runs were "the same measurement in
    every respect that could matter ... the same prompts". That could not be verified,
    and is probably false.

    `generate()` draws every event first and *then* renders, from a single RNG stream.
    Events are therefore stable across corpus sizes (same ids, same facts, same
    governed labels, which is why the eval set checked out) but rendering begins at a
    stream position that depends on `n_events`, so **the same task is worded differently
    in corpora of different sizes**. The eval task ids are identical for every
    `n_events` at or above 632; the prompt hash is different for every one of them.

    Run B used `--events 800`. Run A predates the change that made artifacts record
    `n_events` at all, so its corpus size is unknown and its prompts cannot be
    reconstructed. The observed differences are therefore confounded between decode
    variation and a difference in the prose the model was shown, and nothing here
    separates them.

    The provenance gap that makes this unresolvable is the one closed earlier the same
    day, by recording `n_events` in the artifact. Finding this is what the fix was for;
    it arrived one run too late to rescue these two.

    **What stands:** the finding itself, which never depended on this section. Every
    value in both runs sits between 0.45 and 0.55 against a ceiling of 1.000 and a floor
    of 0.693. **What is withdrawn:** the claim that a 95% interval failed to cover an
    identical re-run, and the claim that the shot-count ordering reverses between
    identical runs. Both may well be true; neither is established by these two runs.

    A controlled replication (two runs at the same recorded `--events`, on the same
    commit) **has now been run, and is reported below.** The table immediately
    following is retained as the record of what was seen in runs A and B, not as
    evidence for what caused it.

The two runs used the same 600 evaluation tasks, verified identical by task id and
ground truth, the same model, and temperature 0.0 with seed 7 on both. They may not have
used the same prompts, for the reason given above.

| Shots | Run A, 2026-08-01 | Run B, 2026-08-02 | Difference | Run A's 95% interval |
| --- | --- | --- | --- | --- |
| 0 | 0.5234 | 0.5126 | -0.011 | [0.484, 0.565] |
| 2 | 0.4683 | 0.4534 | -0.015 | [0.427, 0.509] |
| **4** | **0.5147** | **0.4523** | **-0.062** | **[0.475, 0.557]** |
| 8 | 0.5142 | 0.5492 | +0.035 | [0.473, 0.556] |

**Two things were observed. Neither is attributed, for the reason above.**

*A 95% interval did not cover the other run's point estimate.* At four shots, Run A
reported [0.475, 0.557] and Run B's point is 0.4523, below the bottom of it. Read as
decode variation this would say the interval understates uncertainty; read as a corpus
difference it says only that two different renderings score differently, which is
unremarkable. The runs cannot distinguish these.

*The ordering of the conditions differs.* Run A puts eight shots at 0.5142, below its
zero-shot 0.5234; Run B puts eight shots at 0.5492, above its zero-shot 0.5126. Same
ambiguity: a genuine reversal between identical runs would be the stronger form of the
power argument, and a reversal between differently-worded corpora would be a fact about
two corpora.

## 5c. The generator defect behind 5b, and the fix

`src/pharos/generate.py`, `tests/test_generate.py`

The confound named in 5b was a defect in the generator, not a fact about decoding. It
is recorded here because the manuscript's self-audit section cites this page as the
long-form record of it.

`generate()` drew **every** event before rendering **any** of them, from one
`random.Random(seed)`. Event drawing consumes a variable number of values, so rendering
began at a stream position set by `n_events`. Measured against the pre-fix generator at
seed 7:

| Compared corpora | Report ids | Fact assignment | Governed label | Rendered text |
| --- | --- | --- | --- | --- |
| 40 vs 80 events | 100% | 21% | 52% | **0%** |
| 200 vs 600 events | 100% | 16% | 52% | **0%** |
| 200 vs 800 events | 100% | 14% | 52% | **0%** |
| 632 vs 800 events | 100% | 15% | 50% | **0%** |

**No report was worded identically across two corpus sizes, at any pair.** The checks a
reader would think to run (do the task ids line up, does the ground truth agree)
pass at 100%, which is why this survived as long as it did. Any two model-backed
measurements taken at different `--events` were comparing different corpora.

The fix derives a stream per event from `sha256(f"{seed}:{index}:{purpose}")`, so a
smaller corpus is an exact prefix of a larger one, field for field including text.
`tests/test_generate.py::test_a_smaller_corpus_is_an_exact_prefix_of_a_larger_one`
asserts every field; it fails on the first report against the pre-fix generator.

??? warning "The corpus changed, and the measurements were re-derived on it"
    The gate was re-run first and still passes, at a surface baseline of 0.6545 against
    a ceiling of 0.72 (it was 0.6559 before), and the class-conditional channel mix is
    unchanged to within a tenth of a point, so the corpus remains usable and remains
    the same instrument. Individual findings' numbers moved anyway, and two conclusions
    moved with them ([3b](03b-over-escalation.md)
    and [17](17-hard-or-wrong.md)).

    **Re-derived on the corrected corpus (2026-08-03):** the model-free measurements,
    the six-model sweep, label fidelity, federation eligibility, decode stability, and
    rule learnability.

    **Re-derived on 2026-08-04:** `edge_cost`, `adapter_learnability` and the
    `review_adapter-*` artifacts behind findings 6 and 10. The adapters are LoRA
    fine-tuning runs, so they waited for a cluster A100.

    `external_gate_validation` is unaffected: it runs the gate against three public
    corpora and never calls this generator.

??? danger "How this was found, which is the part worth keeping"
    Not by inspection. The property was asserted in a test whose three load-bearing
    assertions (`fact_ids`, `label`, `text`) had been deleted, leaving three that
    pass whatever the generator does. The suite was green at 508 passing and 94.45%
    branch coverage with the defect fully present, and the manuscript already described
    the fix as shipped. A test named for a property it no longer checks is worse than no
    test, because it answers the question a reviewer would otherwise ask.

## 5d. The controlled replication, and what it settles

`results/learnability.json`, `results/learnability_replication.json`

Runs A and B could not separate decode variation from a corpus difference. Runs C and D
can, because the generator defect that confounded A and B is
[fixed](#5c-the-generator-defect-behind-5b-and-the-fix) and both were run at
`--events 800`, seed 7, 600 evaluation tasks, temperature 0, on commits whose
corpus-defining code and prompt path are **byte-identical** (`git diff` over
`generate.py`, `labels.py`, `world.py`, `tasks.py`, `scenarios/` and
`measure_rule_learnability.py` is empty between them). The only difference between C
and D is when they ran.

| Shots | Run C | Run D | Difference | Unparsed C -> D |
| --- | --- | --- | --- | --- |
| 0 | 0.4815 | **0.5067** | **+0.0252** | 4 -> 0 |
| 2 | 0.4329 | **0.4549** | **+0.0220** | 41 -> 35 |
| 4 | 0.4356 | 0.4356 | 0.0000 | 10 -> 10 |
| 8 | 0.4849 | 0.4849 | 0.0000 | 4 -> 4 |

**Reproduction is per-condition, not global.** Four and eight shots return *bit-identical
confusion matrices* (183/330/74/3 and 188/307/101/0, every cell) while zero and two
shots move by more than two points. Finding 9's claim that a single-pass measurement
reproduces exactly is therefore true of half these conditions and false of the other
half, in one run of one script.

**The two that moved are exactly the two whose unparsed count changed**, and the
verdicts moved with them: at zero shots, 14 items crossed from false positive to true
negative on top of the 4 that became parseable. Four conditions is not enough to call
that a mechanism, and it is enough to say the variation is not uniform decode noise:
it is concentrated in the conditions where the model's output format was itself
unstable.

!!! danger "The headline comparison changes sign between two controlled runs"
    Eight shots against zero is **+0.0034 in run C and -0.0218 in run D**. The
    comparison finding 5 withdraws does not merely fail to reach significance; its
    *direction* is not stable across two runs that differ in nothing but the hour they
    were executed.

    The largest per-condition move is 0.0252, which is **seven times** the 0.0034 gap
    that a reader might have called a lift. This is the evidence 5b reached for and did
    not have: the withdrawal of the eight-shot lift is not caution, it is required. A
    difference smaller than the measurement's own controlled run-to-run variation is not
    a small effect, it is not an effect.

**What this does *not* say.** Two runs bound nothing tightly, and this is two runs. It
establishes that variation at this magnitude occurs, not its distribution. The six-point
precaution stated below was set before this measurement and survives it comfortably; the
useful sharpening is that the variation is condition-dependent, so a per-condition
interval computed within a single run does not capture it.

**What survives untouched.** The finding is that in-context learning does not close the
gap, and every value in both runs sits between 0.43 and 0.51 against a stated-rule
ceiling of 1.000 and a majority floor of 0.685. An eight-point band is irrelevant to a
claim about a fifty-point shortfall, whichever source it comes from. This section was
never load-bearing for the finding; it was an attempt to strengthen a caveat, and it
overreached.

**The precaution stands even though the evidence for it does not.** Whichever source
produced these differences, both are live in any model-backed comparison here, so the
rule is unchanged: a gap under roughly six points between two model-backed conditions
is unsupported without replication at a *recorded* corpus size. Two claims sit in that
range and both were already declined on other grounds:
[finding 5](05-in-context-learning.md)'s shot-count ordering, and
the six-model ordering in
[finding 3b](03b-over-escalation.md), which the
text refuses to present as a ranking. Two claims this project does make (recall
exactly 1.000 in every model, and a consensus cliff from 1.000 to 0.660) are far
outside that band. [Finding 10](10-inherited-standards.md)'s
inheritance to within 0.020 is inside it, and is smaller than the 0.025 that one
condition moved between runs C and D.

!!! note "What would settle it, and what is queued"
    Two runs bound nothing even when they are controlled, and these were not. Two
    instruments settle it between them.

    *For decode variation:* the per-task cross-run disagreement rate, measured by
    [finding 9](09-repeated-prompts.md),
    whose sample was raised from 30 to 300 because 0 of 30 admits a rate as high as
    9.5%, more than enough to produce everything above on its own.

    *For the corpus:* a repeat of this measurement at `--events 800`, matching Run B
    exactly, with the size now recorded in the artifact. If the numbers reproduce, the
    differences above were rendering. If they do not, they were decode.

??? warning "Retracted 2026-08-01: the eight-shot lift"
    An earlier version of this table, measured at **30** tasks, reported 8 shots at
    accuracy 0.571 against a zero-shot floor of 0.493 and described the best
    condition as closing 19% of the gap to the ceiling. The
    [power analysis](test-sizes.md) priced that 0.078 gap as
    unresolvable at 30 tasks and put the size needed at roughly 600.

    Remeasured at 600: **8 shots scores 0.514 against a zero-shot 0.523**. The lift
    is not smaller than reported, it is absent, and the point estimate is slightly
    negative. The claim is withdrawn.

    One further statement from that version survives and is worth keeping: no pair of
    shot counts is separated. That was true at 30 tasks and remains true at 600 under
    the difference test, which is a stronger result than it sounds, because it now
    rests on intervals a fifth as wide.

    This is the second finding here overturned by buying more evaluation rather than
    by any change of method, and both were flagged in advance by the power table.
    That is the table working as intended.

Three caveats, because this result is still easy to over-read:

- **Unparsed answers are not evenly distributed.** 10 of 600 at four shots against 4
  at eight, and an unparsed answer is carried separately rather than scored as wrong.
  The variation is unexplained and is a reason to treat the 4-versus-8 ordering as
  noise even beyond what the intervals say.
- Eight shots is roughly 1,300 words of examples before the target case, so
  long-context dilution is an unseparated confound.
- **In-context learning is not gradient learning.** Eight examples in a prompt and
  a LoRA trained on 1,140 tuples are different mechanisms, and the first failing
  does not establish that the second will:
  [finding 6](06-fine-tuning.md) shows it does
  not.

The useful conclusion is about sequencing, and it is now stronger than when the
lift looked real. The cheap proxy for the design's central premise came back
**negative**, not merely inconclusive, so the premise cannot be validated cheaply and
the adapter experiment is the thing that decides. What the ceiling establishes is
where the bottleneck sits: a model that reaches F1 1.000 when told the rule is not
short of capability, it is short of the rule, so rule *acquisition* is the whole
question.
