---
description: Someone who knows the right answers can rescue a fleet whose majority is wrong. The number of cases they must check climbs fast as more of the fleet is wrong, and it differs a lot from corpus to corpus. In our tests it never rescued a fleet in which everyone was wrong.
---

# 19. An authority of record repairs the cliff, and its price explodes

Someone who knows the right answers can rescue a fleet whose majority is wrong. The number of cases they must check climbs fast as more of the fleet is wrong, and it differs a lot from corpus to corpus. In our tests it never rescued a fleet in which everyone was wrong.

`scripts/measure_authority_anchors.py`, `results/authority_anchors.json`

??? warning "Corrected 2026-08-06: the four-wrong row was repairing nothing"
    This finding scored a repair as `agreement >= 0.95`, full stop. Its two siblings,
    the audit-policy sweep of [finding 20](20-where-to-audit.md)
    and the blind-spot sweep of [finding 21](21-blind-spot.md),
     both additionally require that some *unanchored* label actually changed, because
    anchoring a task the estimator gets wrong removes it from the denominator and lifts
    the score without correcting anything. Finding 21's threshold table was withdrawn
    over exactly that. This script measures the same quantity on the same corpus and the
    guard was never mirrored to it.

    Mirroring it moves one published number. The **four-wrong row** reported a price of
    **0 anchors**, which read as "a minority wrong standard repairs itself for free". It
    now reads **not reached**, which is the truthful statement: at four of nine wrong the
    estimator makes no errors to begin with, so there is nothing for an authority to
    correct and no budget at which a correction occurs. A control row was being published
    as a result.

    Every other price is unchanged (12 at a bare majority, 80 at six of nine, 150 at
    seven, never at nine) because in those compositions the anchors were doing real
    work all along. The correction narrows what the finding claims rather than moving it.
    (Those three numbers moved later, when finding 26 swept the corpus rather than the
    anchor draw. The retraction below carries the ranges; only the "never at nine"
    survived as stated.)

Finding 18 localised the cliff to non-identifiability, and
[finding 17](17-hard-or-wrong.md)
already showed no better estimator escapes it from the data alone. What breaks a
relabelling degeneracy is an **exogenous** label: a task whose disposition is asserted
by an authority rather than inferred from the fleet. That is the *authority of record*
the build order has owed since step 3, and this prices it.

**The scoring rule is the methodology.** An anchored task's label was handed over, so
counting it would measure how many answers the authority supplied rather than what they
bought. Every number below is computed **only over unanchored tasks**.

<!-- BEGIN GENERATED: authority-grid -->
| Wrong of 9 | 0 | 1 | 2 | 3 | 5 | 8 | 12 | 20 | 30 | 50 | 80 | 100 | 120 | 150 | 180 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 | 0.660 | 0.660 | 0.660 | 0.660 | 0.656 | 0.653 | 0.645 | 0.629 | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 6 | 0.660 | 0.660 | 0.660 | 0.660 | 0.656 | 0.653 | 0.645 | 0.629 | 0.647 | 0.653 | 0.633 | **1.000** | 1.000 | 1.000 | 1.000 |
| 7 | 0.660 | 0.660 | 0.660 | 0.660 | 0.656 | 0.653 | 0.645 | 0.629 | 0.647 | 0.653 | 0.633 | 0.652 | 0.692 | **1.000** | 1.000 |
| 9 | 0.660 | 0.660 | 0.660 | 0.660 | 0.656 | 0.653 | 0.645 | 0.629 | 0.647 | 0.653 | 0.633 | 0.652 | 0.692 | 0.667 | 0.636 |

Agreement over unanchored tasks only, at anchor seed 909. Bold marks each composition's first budget reaching 0.95; that crossing moves with the draw, which is what the table below reports.
<!-- END GENERATED: authority-grid -->

**The price is not linear and it is not a curve.** It is a second threshold, and it
moves far faster than the fleet's error does:

<!-- BEGIN GENERATED: authority-price -->
| Wrong of 9 | Audited items needed (median) | Share of the round | Range over 21 draws | Draws that reached it |
| --- | --- | --- | --- | --- |
| 4 | not reached within 180 | n/a | n/a | 0 of 21 |
| 5 | 12 | 6.0% | 2–30 | 21 of 21 |
| 6 | 80 | 40.0% | 50–100 | 21 of 21 |
| 7 | 150 | 75.0% | 120–180 | 21 of 21 |
| 9 | not reached within 180 | n/a | n/a | 0 of 21 |

Threshold for 'repaired' is agreement ≥ 0.95 on unanchored tasks, over a corpus of 200. The median is taken over 21 anchor draws with draws that never repair ordered last, so a composition most draws fail to repair reports no number rather than the sweep's upper edge.
<!-- END GENERATED: authority-price -->

At a bare majority an authority ruling on a **median of twelve items in two hundred**
restores the estimate on the **93** that remain scorable. One analyst further and the
same repair costs **two fifths of the round**; two further, three quarters.

!!! danger "Retraction: these prices are one corpus, and it is a cheap one"
    Finding 26 swept the corpus these anchors are drawn from. The twelve above is the
    second-cheapest of eight draws: the bare-majority price spans a **median of 5 to 80**
    audited items, six of nine **80 to 120**, and seven of nine **120 to 180**. At
    seven of nine, one draw prices nothing at all, repairing in only 5 of its 21 anchor
    draws. The 21-draw median quoted here is a robustness check over *anchors*, which
    reads like one over the experiment and is not: the corpus was the dimension nobody
    varied.

    What survives untouched is the negative, which is the half this finding is quoted on:
    **no budget on the ladder repairs unanimity, in any draw.** Quote the range for a
    price and the invariant for the bound.

The
mechanism is visible in the M step: an anchored task constrains every contributor's
confusion matrix, but the unanchored majority still outvotes it, so the anchors have to
reach a share that dominates the estimate rather than merely inform it.

!!! danger "A partial budget is briefly worse than none"
    The curve is not monotone. At 6 of 9 wrong, 80 anchors scores **0.633** against
    **0.660** with no anchors at all. A programme that funds an audit at a fraction of
    what the crossing requires does not buy a fraction of the benefit; it buys slightly
    less than nothing until it clears the threshold. This is the practical warning in
    the finding, and it is the reason to report the threshold rather than a rate.

??? warning "Retracted: this finding published a single draw, and the price moved"
    Earlier versions of this section reported one number per composition, read off one
    anchor draw: 5 items at a bare majority, 100 at six wrong, 150 at seven, and **180
    at unanimity**. Those were not reproducible. Making the draw *nested* across
    budgets, so that a larger budget audits a superset rather than a fresh sample,
    which is the property the targeted policies in
    [finding 20](20-where-to-audit.md)
    have by construction, changed which items each seed picks and moved the
    bare-majority price from 5 to 30, with no change to the method being priced.

    A quantity that mobile under a re-draw is not a price, so the sweep now runs 21
    draws and the table reports the median with its range. The bare-majority price
    ranges **2 to 30 items across draws**, a factor of fifteen, and reporting any single
    one of those as *the* answer overstates the precision by that much. The spread is
    the finding the point estimate was hiding.

    The unanimity row's 180 does not survive at all: across all 21 draws, **no budget up
    to 180 of 200 repairs the unanimous fleet**. The earlier 1.000 came from one draw
    clearing the bar on the twenty tasks left unanchored, which `validity.small_n`
    flags. The corrected result agrees with what the design predicted, and the
    prediction is now stated as measured rather than as an aside.

!!! note "What the unanimity row is and is not"
    At 9 of 9 the fleet is unanimous, so there is no disagreement to estimate from and
    the estimator has nothing to work with. No affordable budget repairs it, and that is
    the point of carrying the row: it shows where the mechanism stops being a mechanism.
    An authority that has to rule on nine items in ten has not been assisted by a fleet
    even when the remaining tenth comes out right, so the row is a control rather than a
    result.

    Anchors are drawn uniformly and without regard to difficulty. An authority that
    audited the *hardest* items would score better and would be assuming the question:
    knowing which items are hard is knowing where the fleet is wrong, which is what the
    estimate was meant to establish. Uniform is the honest floor; a targeted policy can
    only beat it. The draw is nested across budgets so that a column of the sweep moves
    the budget alone: with a fresh sample per budget, two adjacent cells differ in both
    how many items were audited and which, and a threshold read off that comparison
    cannot say which of the two it is measuring.
