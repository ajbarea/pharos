---
description: A mistake the whole fleet shares can still leave a mark. Cases that rest on the ignored source are called routine too often. A test on the summed votes shows which source it is, as long as the source of every report is known.
---

# 22. The trace a blind spot leaves after it stops leaving disagreement

A mistake the whole fleet shares can still leave a mark. Cases that rest on the ignored source are called routine too often. A test on the summed votes shows which source it is, as long as the source of every report is known.

`scripts/measure_channel_bias.py`, `results/channel_bias.json`

[Finding 21](21-blind-spot.md) ended
badly and left a specific question. A fleet unanimously sharing a channel blind spot is
corrupted on a slice of the corpus, every deployable audit policy falls to chance on it,
and an oracle on the same data still finds every affected item, so the tasks are
identifiable in principle and invisible in practice. **A deployment cannot tell which
regime it is in.**

That conclusion had a hidden premise. Every signal used to that point was built from
*disagreement*, and unanimity is the absence of disagreement. But disagreement is not
the only observable. The fleet's verdict **rate** is one too, and it can be conditioned
on public structure rather than on who said what.

**The statistic is a conditional independence test.** For an unbiased fleet, whether a
task happens to carry a particular channel should say nothing about the verdict once you
already know how much evidence the task shows:

$$V \perp C \mid E$$

with $V$ the fleet's significant-rate, $C$ whether the task carries the channel, and $E$
the count of defining facts visible. A shared blind spot breaks exactly that: at a fixed
evidence level, tasks whose evidence arrives through the discounted channel are called
routine more often. **Conditioning on $E$ is what makes it a test rather than a
correlation**: channels are not spread evenly across difficulty here, and an
unconditioned comparison would report an effect for any channel, which is the confound
finding 21 had to retract a claim over.

Significance is a within-stratum permutation null, matching the gate's idiom: channel
labels are shuffled *inside* each evidence level, preserving the difficulty distribution
and destroying only the association under test.

<!-- BEGIN GENERATED: channel-bias -->
**Verdict noise 0.00**

| Blind of 9 | `SENSOR` | `LIAISON` | `LEGAL` | `PARTNER` ‡ |
| --- | --- | --- | --- | --- |
| 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.028) |
| 2 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.056) |
| 3 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.083) |
| 4 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.111) |
| 5 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.139) |
| 7 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.194) |
| 9 | 1.0000 | 1.0000 | 0.0545 | **0.0002** (-0.250) |
| threshold control | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Verdict noise 0.05**

| Blind of 9 | `SENSOR` | `LIAISON` | `LEGAL` | `PARTNER` ‡ |
| --- | --- | --- | --- | --- |
| 0 | 0.4070 | 0.8110 | 0.7980 | 0.0643 |
| 1 | 0.7020 | 0.9540 | 0.5980 | 0.0012 |
| 2 | 0.8110 | 0.9810 | 0.3150 | **0.0002** (-0.077) |
| 3 | 0.8670 | 0.9190 | 0.2120 | **0.0002** (-0.105) |
| 4 | 0.9330 | 0.8780 | 0.2020 | **0.0002** (-0.129) |
| 5 | 0.9380 | 0.9500 | 0.0459 | **0.0002** (-0.145) |
| 7 | 0.8590 | 0.9500 | 0.0057 | **0.0002** (-0.181) |
| 9 | 0.8840 | 0.9330 | 0.0119 | **0.0002** (-0.242) |
| threshold control | 0.9070 | 0.4860 | 0.4600 | 0.1040 |

**Verdict noise 0.15**

| Blind of 9 | `SENSOR` | `LIAISON` | `LEGAL` | `PARTNER` ‡ |
| --- | --- | --- | --- | --- |
| 0 | 0.1120 | 0.7570 | 0.6450 | 0.3720 |
| 1 | 0.2610 | 0.5120 | 0.6640 | 0.1860 |
| 2 | 0.4500 | 0.4520 | 0.5690 | 0.0217 |
| 3 | 0.7050 | 0.3790 | 0.5370 | 0.0017 |
| 4 | 0.8260 | 0.2800 | 0.6250 | **0.0002** (-0.102) |
| 5 | 0.8610 | 0.5320 | 0.1900 | **0.0002** (-0.137) |
| 7 | 0.8390 | 0.7090 | 0.1810 | **0.0002** (-0.166) |
| 9 | 0.9080 | 0.6340 | 0.1360 | **0.0002** (-0.192) |
| threshold control | 0.8590 | 0.4110 | 0.6920 | 0.2810 |

One-sided permutation p-values against a within-stratum null over 4200 permutations, computed as (b+1)/(m+1) so the floor is 2.4e-04 and never zero. Bold is a detection at p ≤ 0.001, with the stratified gap beside it. ‡ is the channel the fleet actually discounts.

Read the **gap** for extent and the p-value for detection. The gap is linear in the blind share; the p-value saturates at its floor once an effect is comfortably significant and cannot distinguish shares above that point. p = 1.0000 on a noiseless fleet is not a missing value: with every analyst deterministic, each task's rate is fixed by its evidence stratum, every permutation returns the observed gap, and b = m exactly.
<!-- END GENERATED: channel-bias -->

**It survives unanimity.** At nine of nine blind (precisely where finding 21's
policies score at chance) the discounted channel sits at the smallest p-value 4200
permutations can produce, at every noise level measured, while no other channel and no
healthy fleet is detected anywhere. The statistic reads the *level* of the fleet's
verdict rather than its spread, so the disappearance of dissent costs it nothing. That
is the finding, and it holds.

??? warning "Corrected 2026-08-06: this was a z-score, and should have been a p-value"
    A permutation test exists so the null's shape need not be assumed. This one then
    standardized against that null's mean and standard deviation and compared the
    result to three sigma, which puts the normality assumption back in the last step.
    It was wrong in three ways at once:

    - **It was undefined exactly where the controls live.** A noiseless fleet gives
      every permutation the same gap, so the null's standard deviation is zero and z
      is a division by it. The code turned that into `0.0`, and both negative controls
      "passed" from that division rather than from evidence. The finding described one
      of them as the load-bearing control that could have voided the result. It could
      not have.
    - **It invited a fix in kind.** The first repair drew the null 21 times and reported
      the median z, spending 4200 permutations to estimate a quantity that one pooled
      null of 4200 estimates better.
    - **It claimed unearned precision.** A z of 8 asserts a tail probability far beyond
      what any finite number of shuffles can evidence.

    The measurement now reports a one-sided permutation p-value,
    $p = (b + 1)/(m + 1)$, following Phipson and Smyth (2010): the permuted draws *are*
    an exact discrete null distribution rather than an estimate of a tail probability,
    so the observed value counts as one of its own draws. The naive $b/m$ understates
    by about $1/m$ and can report zero, which no finite number of permutations
    supports.

    Everything the old special-casing existed for dissolves. A noiseless control has
    every draw at least as extreme, so $b = m$ and $p = 1.0$: the correct answer, by
    construction, with no `n/a` and no refusal logic. The invariance across shares is
    gone too, and was never the right thing to report.

!!! info "Detection and extent are different numbers, and now say so"
    A p-value saturates. Once an effect is comfortably significant it sits on the floor
    $1/(m+1)$ (here $2.4 \times 10^{-4}$) and stays there however much larger the
    effect grows, so equal p-values across shares say nothing about the shares. The
    **stratified gap** is the extent measure and always was: it is linear in the blind
    share, running $-0.028$ at one blind analyst to $-0.250$ at nine, in the ratio
    $1:9$.

    So the table reports the gap beside the p-value wherever a channel is detected.
    Detection reads the p-value, extent reads the gap, and neither is asked to do the
    other's job. The claim previously made here (that a statistic which cannot vary
    with the share cannot report the share) was true of the z-score and is not a
    property of the measurement.

**Where the floor actually sits.** At $\alpha = 0.001$, matching the one-sided tail of
the three-sigma convention the gate uses elsewhere:

| Verdict noise | Detected from | Not detected at |
| --- | --- | --- |
| 0.00 (idealized) | 1 of 9 | --- |
| 0.05 | 2 of 9 | 1 of 9 ($p = 0.0012$) |
| 0.15 (`inattentive`) | 4 of 9 | 3 of 9 ($p = 0.0017$) |

The noiseless row is the one this finding was first reported on, and it is a degenerate
fleet rather than a clean one. On a fleet that makes mistakes at the rate this project
already treats as realistic, the detector needs **roughly a third to a half** of the
fleet: still well short of the unanimity that defeats every audit policy in
[finding 20](20-where-to-audit.md), which
is the comparison the finding exists to make.

Note how narrowly the two borderline rows miss: $0.0012$ and $0.0017$ against a
threshold of $0.001$. A less strict $\alpha$ would move the floor down a row in both
cases. The threshold is held at the gate's own convention rather than chosen to make
the finding read better, which is the only defensible way to pick one.

**What this does not claim.** It detects a blind spot aligned with a *known, public*
partition of the corpus: here the compartment a report arrived through. A shared error
that follows no observable partition would leave no trace in this statistic either, and
nothing here says how to find one. What has changed is narrower and still worth having:
the specific regime finding 21 left as undetectable is detectable, cheaply, from data the
aggregator already holds.
