---
description: Several earlier results came from a single corpus. We repeated them on up to eight. Most held in most of them, but finding 23's result that one method finds every corrupted item held in only one, and the prices in finding 19 vary widely.
---

# 26. Findings 20 to 23 were measured on one corpus, and one of their headlines was that corpus

Several earlier results came from a single corpus. We repeated them on up to eight. Most held in most of them, but finding 23's result that one method finds every corrupted item held in only one, and the prices in finding 19 vary widely.

[Finding 24](24-tipping-point.md)
established that the committed corpus seed is favourable: at fleets of fifteen and
twenty-five it survives a bare majority where most draws do not. That was measured on the
crossing scan alone. The four scripts behind findings 19 through 23 each hard-coded
`SEED = 7` and **did not accept a seed at all**, so the corpus was not a sweepable
dimension of this project's headline governance results.

It is now. Three defects surfaced before a single policy was scored, all of the same kind
as the `--fleet` defect finding 24 found, and all invisible from the committed artifact.

!!! danger "The script had never run on a corpus that was not seed 7"
    `measure_audit_policy.py`'s budget ladder ended at a hard-coded 95 while the
    *auditable pool* it draws from is a property of the draw. Over eight draws the pool
    ranges **83 to 99**, so the ladder exceeded it and the script exited non-zero on
    **four of eight** draws. The ladder is derived from the pool now and the artifact
    publishes both the requested and the used form.

    That 97 was not only a constant in code. It had been quoted elsewhere as the reason
    finding 19's share of the round overstates the real price. The direction of that
    argument survives; the number does not.

<!-- BEGIN GENERATED: corpus-sensitivity -->
| Claim | Finding | Holds in | Of draws |
| --- | --- | --- | --- |
| `margin` ties the oracle bound at 5 of 9 | 20 | **8** | 8 |
| `margin` ties the oracle bound at 6 of 9 | 20 | **8** | 8 |
| `margin` ties the oracle bound at 7 of 9 | 20 | **6** | 8 |
| `margin` beats a uniform draw at 5 of 9 | 20 | **7** | 8 |
| `margin` beats a uniform draw at 6 of 9 | 20 | **8** | 8 |
| `margin` beats a uniform draw at 7 of 9 | 20 | **6** | 8 |
| Disagreement policies sit at chance at unanimity | 21 | **7** | 7 |
| Provenance ties the oracle bound | 23 | **6** | 7 |
| Provenance finds *every* corrupted item | 23 | **1** | 7 |
| No policy repairs an unanchored label | 23 | **7** | 7 |
| Nothing repairs unanimity, at any budget | 19 | **8** | 8 |
| Confidence abstention fails at unanimity | 28 | **7** | 7 |
| Its textbook inversion fails too | 28 | **7** | 7 |
| Provenance abstention beats every untargeted draw | 28 | **7** | 7 |
| Provenance abstention ties the bound | 28 | **5** | 7 |
| Confidence abstention works on *random* error | 28 | **5** | 7 |
| Blinded channel detected, controls silent | 22 | **8** | 8 |
| The shape index is calibrated on a healthy fleet | 29 | **7** | 7 |
| It rises with the shared share | 29 | **7** | 7 |
| It picks the winning rule in every cell | 29 | **3** | 7 |

Finding 29's index picks the rule that wins in **56 of 64** decidable cells across 7 draws. What a wrong call costs is **0.011 to 0.050** of published error rate, and the committed corpus is at the cheap end: quoting its 0.011 as the price of a wrong call would be reporting the draw again.

Fleet of 9, 8 corpus draws, every denominator stated. Finding 21's experiment needs a blind channel orthogonal to item difficulty and refuses to run where they are entangled, so it is constructible on **7 of 8** draws; a draw that cannot host the negative control says nothing about the finding and is excluded rather than counted against it.

The auditable pool an audit budget is a fraction of ranges **83 to 99**, not the 97 the script documented. Provenance recovers **0.75 to 1.00** of corrupted items against every disagreement-reading policy's 0.25 or less, so the *advantage* is robust even where the 1.00 is not.

Finding 19's anchor prices are a median over 21 *anchor* draws inside one corpus, and the corpus moves them. Across 8 draws, the median number of audited items an authority of record must rule on spans a bare majority **5 to 80**, six of nine **80 to 120**, seven of nine **120 to 180** (priced in 7 of 8 draws). The committed corpus ranks 2 of 8 at a bare majority, 2 of 8 at six, 2 of 7 at seven when the draws are ordered cheapest first, so it is not a worst case and not a typical one. The published single numbers were one draw's, not the price.

At seven of nine, one draw (seed 101) repairs in only **5 of 21** anchor draws, so it has no median at all: on that corpus an authority usually buys nothing within the ladder. That draw is reported here rather than dropped from the range.

What does not move is the negative. **No budget on the ladder repairs unanimity, in any draw**, which is the claim finding 19 is quoted on outside this repository, and the one the open problem is shaped by.
<!-- END GENERATED: corpus-sensitivity -->

**The bound holds below the crossing, and not above it.** `margin` ties the oracle bound
in **8 of 8** draws at five and six wrong, and in **6 of 8** at seven. A policy tying the
bound means no better selection rule exists on this signal, so the tie is the claim worth
having, and it is now bounded by where the fleet is hardest to repair at all, rather than
stated everywhere.

!!! danger "Retraction: this sweep's own first headline counted a tie that never happened"
    The version of this finding published on 2026-08-07 reported the tie holding in
    **every draw at every composition** and called it the most robust result in the
    governance set. That was a scoring defect in the sweep, not a result. A cell where
    *neither* `margin` nor the oracle repaired at any budget (both thresholds `None`)
    compared equal and was counted as a tie. Seed 202 at seven wrong is such a cell, and
    that single cell was the whole of the invariant.

    Two consequences, both in the table above. The tie at seven wrong is 6 of 8, not
    7 of 7. And the denominator itself was wrong: `nothing_repaired` was derived from the
    policies failing rather than from the corpus, so seed 101 at seven wrong (a fleet
    that *was* broken and that nothing in the ladder repaired) was dropped from the
    denominator instead of counted. It is read off the budget-zero oracle row now, which
    is where `measure_governance_sensitivity` already read it.

    Found by an independent review of the pull request that introduced it, before it was
    merged. It is the same shape as the defect the finding is about: a comparison that
    was never made, reported as one that held.

**Finding 21's row was vacuous, and now is not.** `disagreement_policies_at_chance` read
its policy list from a `deployable` key the blind-spot artifact has never had, so the
comparison ran over an empty list and `all()` returned true without scoring a single
policy. The row read 7 of 7 and measured nothing. Scored against the four deployable
policies by name, it still reads **7 of 7**. The claim was true, and it had not been
tested. Every policy's rate is recorded per draw now, so the prose comparison can be
checked against the artifact rather than taken on trust.

What moves next is finding 23's number.

!!! danger "Retraction: 'provenance finds every corrupted item' is one draw in seven"
    [Finding 23](23-finding-the-slice.md)
    reports a hit rate of **1.00** against uniform's 0.10 and margin's 0.15, tying the
    oracle exactly. Across seven draws that can host the experiment, the channel policy
    recovers **0.75, 0.80, 0.80, 0.90, 0.90, 0.75**, and on the committed corpus alone
    **1.00**.

    The 1.00 is not a property of the policy. On five of those seven draws **the oracle
    itself does not find everything**, so there was nothing for any policy to reach. And
    at one draw the channel policy scores 0.90 where the oracle finds all of them, so it
    **loses to the bound** rather than tying it: the tie holds in six of seven, not seven
    of seven.

    Two claims were being reported as one. *Ties the best any selection rule could do* is
    the result and nearly survives. *Finds every corrupted item* was the corpus.

**The advantage is robust, and it is the part to quote.** Provenance recovers 0.75 to 1.00
of corrupted items in every draw, while every policy that reads disagreement sits at or
below 0.25 in every draw. So the comparison finding 23 rests on holds everywhere it was
tested; only the absolute value moved. Quote the range and the contrast, never the 1.00.

**The negative half is the most robust thing here.** *No policy repairs an unanchored
label* holds in **7 of 7** draws, for the channel policy and the oracle alike. The open
question finding 23 leaves (whether an audited fleet can be made to generalise from what
the authority ruled on) is unaffected by any of this.

!!! note "Finding 21's experiment cannot be built on every corpus, and that is not a failure"
    The blind-spot corpus needs a channel orthogonal to item difficulty, and
    `measure_blind_spot.py` refuses to run when the two are entangled: at seed 23 the
    `PARTNER` compartment carries mean evidence 2.12 against 1.61 without it. That refusal
    is the design working: a negative control that is not orthogonal is not a negative
    control.

    So the experiment is constructible on **7 of 8** draws, and every rate above carries
    that denominator. A draw that cannot host the control says nothing about the finding,
    which is a different thing from a draw that contradicts it, and collapsing the two
    would be the censoring error [finding 20's sweep](20-where-to-audit.md)
    already made once.

**One more thing that moves, and it is small.** The `best_deployable` policy the artifact
names is `margin` in seven draws and `uniform` in one. A sweep that reports a single
winner from a single corpus is reporting the corpus.

This is the fourth single-draw quantity corrected here, after finding 5's shot count,
finding 19's anchor prices, and finding 24's crossing. The class is guarded rather than
re-noticed now: every one of these scripts takes `--seed`, and the test suite fails if a
new governance script does not.

**The last cell is filled, and it was the most expensive one.** Naming
`measure_authority_anchors` as the unswept dimension took an afternoon to close: the
script costs 26 seconds a draw, so the exclusion that called it too slow to sweep had
been guessing. Finding 19's prices move more than any other quantity here: the
bare-majority price spans a median of **5 to 80** audited items where 12 was published,
and the committed corpus is the second-cheapest draw of eight at every composition that
prices at all. The affordability claim was the optimistic end of a range.

The negative survives, and it is the half that carries the argument: **no budget on the
ladder repairs unanimity, in any of the eight draws**. So an authority of record is
costlier than published and still buys nothing where the fleet agrees, which is the shape
the open problem already had.

**What is pinned is now declared.** The multiverse is itself a researcher degree of
freedom, and a sweep that picks its dimensions after seeing which are kind to the result
is not a robustness check. The artifact carries a `multiverse` block naming what varies
(the corpus seed, eight draws) and what is held fixed with the reason for each: the fleet
size, which belongs to finding 24's sweep and would confound this one; the permutation
count, because a p-value floors at 1/(m+1); and the 21 anchor draws, which are the inner
multiverse this one wraps.
