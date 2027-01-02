---
description: A simple vote fails once most of the fleet is wrong. An estimator that also weighs how reliable each analyst is can hold out a little longer in larger fleets. How much longer changes from corpus to corpus, so its tipping point is a range and not a fixed share.
---

# 24. The crossing is a distribution over corpora, not a share, and "a majority" was nine analysts talking

A simple vote fails once most of the fleet is wrong. An estimator that also weighs how reliable each analyst is can hold out a little longer in larger fleets. How much longer changes from corpus to corpus, so its tipping point is a range and not a fixed share.

<!-- BEGIN GENERATED: tipping-point -->
<figure class="chart chart-dots">
<p class="chart-title">Share of the fleet that must be wrong before the estimate breaks</p>
<ul class="rows tall">
<li><span class="name">5 analysts</span><span class="track stacked"><i class="dot" style="left:83.33%;--up:0"></i><i class="dot" style="left:83.33%;--up:1"></i><i class="dot" style="left:83.33%;--up:2"></i><i class="dot" style="left:83.33%;--up:3"></i><i class="dot" style="left:83.33%;--up:4"></i><i class="dot" style="left:83.33%;--up:5"></i><i class="dot" style="left:83.33%;--up:6"></i><i class="dot" style="left:83.33%;--up:7"></i></span><span class="value"><b>60%</b></span></li>
<li><span class="name">9 analysts</span><span class="track stacked"><i class="dot" style="left:46.33%;--up:0"></i><i class="dot" style="left:46.33%;--up:1"></i><i class="dot" style="left:46.33%;--up:2"></i><i class="dot" style="left:46.33%;--up:3"></i><i class="dot" style="left:46.33%;--up:4"></i><i class="dot" style="left:46.33%;--up:5"></i><i class="dot" style="left:46.33%;--up:6"></i><i class="dot" style="left:46.33%;--up:7"></i></span><span class="value"><b>56%</b></span></li>
<li><span class="name">15 analysts</span><span class="track stacked"><i class="dot" style="left:27.75%;--up:0"></i><i class="dot" style="left:27.75%;--up:1"></i><i class="dot" style="left:27.75%;--up:2"></i><i class="dot" style="left:27.75%;--up:3"></i><i class="dot" style="left:27.75%;--up:4"></i><i class="dot" style="left:27.75%;--up:5"></i><i class="dot" style="left:83.33%;--up:0"></i><i class="dot" style="left:83.33%;--up:1"></i></span><span class="value"><b>53% to 60%</b></span></li>
<li><span class="name">25 analysts</span><span class="track stacked"><i class="dot" style="left:16.67%;--up:0"></i><i class="dot" style="left:16.67%;--up:1"></i><i class="dot" style="left:16.67%;--up:2"></i><i class="dot" style="left:16.67%;--up:3"></i><i class="dot" style="left:50.00%;--up:0"></i><i class="dot" style="left:50.00%;--up:1"></i><i class="dot" style="left:50.00%;--up:2"></i><i class="dot" style="left:83.33%;--up:0"></i></span><span class="value"><b>52% to 60%</b></span></li>
</ul>
<figcaption>Each dot is one of 8 corpora, on an axis from 50% to 62%. Fleets of 5 and 9 broke at the same share in every corpus. Larger ones did not.</figcaption>
</figure>
<!-- END GENERATED: tipping-point -->

Findings 19 through 23 all describe the same failure in the same words: *a majority
holds the wrong standard*. Every one of them was measured at nine analysts, where the
estimator recovers the truth at 4 and collapses at 5. The majority and the crossing are
the same cell at that fleet, so the phrase was never wrong. It was never tested either.

Sweeping the fleet and scanning **every** composition rather than the five the ladder
visits separates them.

<!-- BEGIN GENERATED: governance-sensitivity -->
| Fleet | Bare majority | Breaking share (median) | Breaking share (range) | Crossing at the majority | Survives a bare majority |
| --- | --- | --- | --- | --- | --- |
| 5 | 3 | 0.600 | 0.600 – 0.600 | 8/8 | 0/8 |
| 9 | 5 | 0.556 | 0.556 – 0.556 | 8/8 | 0/8 |
| 15 | 8 | 0.533 | 0.533 – 0.600 | 6/8 | 2/8 |
| 25 | 13 | 0.560 | 0.520 – 0.600 | 4/8 | 4/8 |

Every composition from 1 to the fleet size, one EM fit each, over 8 corpus draws, with recovery at agreement ≥ 0.95. The last two columns are counts of draws, not verdicts, and that is the finding: the crossing is a distribution spanning **0.520 – 0.600** rather than a constant, and it becomes *less* predictable as the fleet grows. At five and nine analysts every draw breaks at the same composition; at fifteen and twenty-five the same fleet survives a bare majority on some corpora and not others.

Agreement past the crossing takes 8 distinct values across draws (0.5773 – 0.7882). Within a single draw it is constant at every composition above the crossing, so the failure still has no gradient (a fleet is identified or it is not), but the level it falls to is a property of the corpus.
<!-- END GENERATED: governance-sensitivity -->

**The crossing is a distribution, not a constant, and it gets less predictable as the
fleet grows.** At five and nine analysts every one of eight corpus draws breaks at the
same composition. At fifteen and twenty-five they do not agree with each other: the same
fleet size survives a bare majority on some corpora and fails on others, 2 draws in 8 at
fifteen and 4 in 8 at twenty-five. Across the whole sweep the breaking share spans 0.520
to 0.600.

So the phrase every earlier finding used (*a majority holds the wrong standard*)
names the mechanism exactly at nine analysts and is a coin flip at twenty-five. That is
the part that survives. What does **not** survive is the first version of this finding.

!!! danger "Retraction, 2026-08-07: this finding's own headline was one draw"
    Published a day earlier, finding 24 claimed the crossing sat at a fixed share
    bracketed by `0.533 < s ≤ 0.556`, that fleets of fifteen and twenty-five therefore
    *survive* a bare majority, and that agreement past the crossing is a constant 0.6598.
    All three came from one corpus per fleet, and the committed seed is favourable at
    both larger sizes.

    Over eight draws: the breaking share spans **0.520 – 0.600** and the bracket does not
    hold; a bare majority survives at fifteen in **2 draws of 8** rather than as a
    property; and post-crossing agreement takes **eight distinct values** from 0.5773 to
    0.7882 rather than one.

    This is the third time a single-draw quantity has been published here as a constant,
    after finding 19's anchor prices and finding 5's shot count. The scan now sweeps the
    draw and the artifact reports a median with its range. **A crossing quoted without a
    denominator is not a measurement.**

!!! danger "What this changes about findings 19 and 20"
    The prices those findings publish (a median of 12 audited items to repair a bare
    majority, 20 at six of nine, 30 at seven) are prices for **compositions** measured
    at nine analysts, and they stand. What does not stand is reading them as a price for
    *a bare majority* in general, in either direction: a bare majority is not reliably
    broken above nine analysts, and it is not reliably safe there either.

    Quote the composition and the fleet, never the phrase.

**This half was already on disk, and nobody read it back into the prose.**
[Finding 17's fleet sweep](17-hard-or-wrong.md)
recorded "Dawid-Skene recovers the truth at a bare majority once the fleet reaches 15"
when it ran, and `fleet_sensitivity.json` has carried `dawid_skene_survives_crossing:
true` for fleets 15, 25 and 51 ever since. Findings 19 through 23 were written after
that and went on calling the failure "a majority holds the wrong standard" anyway.

So the new part here is not the fact. It is that the crossing was scanned at every
composition rather than at the crossing alone, over eight draws rather than one; that its
location is a **distribution** whose spread grows with the fleet; and the observation that
the phrase all five later findings share is load-bearing in none of them. The rest is a
claim this repository had already measured and failed to propagate, which is the same
prose-outlives-its-evidence failure these findings have now corrected five times.

**The depth is flat within a draw and not across draws.** Past the crossing, agreement is
the same value at every composition above it (checked in all 32 fleet-and-draw cells)
so the failure still has no gradient: a fleet is identified or it is not. But *which*
level it falls to is a property of the corpus, ranging 0.5773 to 0.7882. The earlier claim
that the depth is a constant 0.6598 was the same one-draw error as the location.

**Reliability weighting buys margin, and less reliably than the first version claimed.**
Plain consensus flips at the majority by definition, at every fleet size. Dawid-Skene
does not, at nine. Above nine it sometimes does and sometimes does not, which is a weaker
statement than the one this finding first made. Finding 12 measured this at nine and
called it "one extra contributor of margin, not an escape", which remains the right
reading of the fleet it had.

!!! note "It is still not an escape"
    The margin is bounded by the same share. A house style that reaches 60% of a fleet
    defeats the estimator at every size measured, and [finding 16](16-shared-habits.md)
    is the reason to expect a house style to reach exactly that far. A larger fleet raises
    the bar; it does not remove it.

**Within one corpus the failure has no middle.** There is no gradual degradation
between the two levels and no partial failure to find: a fleet is identified or it is
not. That is what a relabelling of the latent class looks like, as opposed to a loss of
signal, and it is the sharpest evidence in the repository for the non-identifiability
reading that findings 18 and 19 argue from.

**Everything else in findings 19-23 survives the sweep.** Six invariants were checked at
four fleet sizes: selection beats a uniform draw wherever a repair is needed, and ties
the oracle bound; disagreement collapses to chance at unanimity; provenance recovers
every corrupted item there; no policy repairs an unanchored label, including the oracle;
and the blinded channel is detected at every noise level while every control stays
silent. All six still hold in the saved results, but two of these checks are weaker than
they look ([#140](https://github.com/ajbarea/pharos/issues/140)). The one on disagreement
compared nothing, so it could not fail. The one on the blinded channel would still pass if
a control raised a false alarm. For those two, the evidence is the saved rates and controls themselves: at unanimity every policy
that reads disagreement hits 0.10 to 0.20, and every control is silent. What moved is confined to this finding's own claims about
where the crossing sits and how deep it goes.

??? warning "Two defects the sweep found before it measured anything"
    All four scripts accepted `--fleet` and none of them scaled its *compositions* with
    it, so the flag produced a mislabelled artifact at any fleet but nine. At `--fleet 5`
    the audit policy measured 5-of-5 (unanimity) under the label of a bare majority,
    printed the two rows it had skipped as `none` beside it, where `none` elsewhere means
    *swept and never repaired*, and then named a "best deployable policy" chosen from a
    field in which every entry was unmeasured. The blind spot labelled its unanimity row
    "9 of 5". Compositions are now positions in the fleet
    (`measure_authority_anchors.ladder`), asserted to reproduce every committed constant
    exactly at nine.

    And a repair threshold of `None` meant two opposite things: *no budget repaired it*
    and *there was nothing to repair*. The first run of this sweep read the second as the
    first and reported finding 20 as holding while the crossing row had quietly stopped
    being a failure at all. The two are separated in the artifact now.

A third defect belonged to the sweep itself and is worth recording because it is the
failure mode these findings keep meeting. A smoke run at 300 permutations reported finding
22 as moved. Nothing had moved: a permutation p-value floors at 1/(m+1), so 300
permutations put the entire attainable range above alpha and **no cell could be detected
at any effect size**. The sweep had manufactured a failure to replicate out of its own
argument. It now refuses to run below a permutation count that can clear alpha.
