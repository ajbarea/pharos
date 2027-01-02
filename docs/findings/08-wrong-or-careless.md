---
description: A wrong rule costs as much as a lot of carelessness. A simulated reviewer who asks for two of the three signs and never slips is right in 75% of cases. One with the right rule still does better than that when it slips in 1 case in 5. This counts the reviewers' answers, not what an agent learns from them.
---

# 8. Being right and sloppy beats being wrong and careful

A wrong rule costs as much as a lot of carelessness. A simulated reviewer who asks for two of the three signs and never slips is right in 75% of cases. One with the right rule still does better than that when it slips in 1 case in 5. This counts the reviewers' answers, not what an agent learns from them.

<!-- BEGIN GENERATED: review-sweep -->
<figure class="chart chart-lines">
<p class="chart-title">How often a reviewer's answers are right, by rule and by care</p>
<p class="key"><span class="k-level">always answering routine, 65%</span></p>
<div class="plot" role="img" aria-label="Three lines over slip rates from 0 to 50%. At no slips: asks for all 3 signs (right), 100%, asks for 2 of 3, 75%, asks for 1 of 3, 48%.">
<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
<polyline class="rule-3" points="0.00,7.14 10.00,12.14 20.00,18.57 30.00,31.43 40.00,33.57 60.00,52.14 80.00,75.71 100.00,72.86"/>
<polyline class="rule-2" points="0.00,42.86 10.00,48.57 20.00,52.14 30.00,52.14 40.00,59.29 60.00,58.57 80.00,64.29 100.00,80.00"/>
<polyline class="rule-1" points="0.00,82.14 10.00,82.86 20.00,83.57 30.00,80.00 40.00,85.00 60.00,86.43 80.00,81.43 100.00,83.57"/>
</svg>
<span class="floor" style="bottom:42.86%"></span>
<span class="rule-3" style="bottom:92.86%">asks for all 3 signs (right), 100%</span>
<span class="rule-2" style="bottom:57.14%">asks for 2 of 3, 75%</span>
<span class="rule-1" style="bottom:17.86%">asks for 1 of 3, 48%</span>
</div>
<p class="axis"><span>never slips</span><span>slips 50% of the time</span></p>
<figcaption>Averages of 5 runs over 40 cases. Simulated reviewers.</figcaption>
</figure>
<!-- END GENERATED: review-sweep -->

`scripts/measure_review_sweep.py`, `results/review_sweep.json`

Finding 7 reported target accuracy for eight named reviewers. Each was one point in
a space, and a point cannot say where the edge is. This sweeps the two axes that
move it, over 40 tasks and five review seeds per cell.

The two axes differ in kind, and separating them is the whole point. A reviewer's
**standard** is how many of the three defining facts they require; getting it wrong
is a *systematic* error, reproducible and patterned. Their **carefulness** is how
often they fail to apply their own standard; getting that wrong is *random* error.

Target accuracy against the world, `*` marking cells that clear the 0.650 majority
floor:

<!-- BEGIN GENERATED: review-grid -->
| Standard | slip 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 | 0.40 | 0.50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| needs 1 of 3 | 0.475 | 0.470 | 0.465 | 0.490 | 0.455 | 0.445 | 0.480 | 0.465 |
| needs 2 of 3 | 0.750\* | 0.710\* | 0.685\* | 0.685\* | 0.635 | 0.640 | 0.600 | 0.490 |
| **needs 3 of 3** | **1.000**\* | 0.965\* | 0.920\* | 0.830\* | 0.815\* | 0.685\* | 0.520 | 0.540 |
<!-- END GENERATED: review-grid -->

??? danger "Re-measured 2026-08-03, and the headline claim of this finding is withdrawn"
    This said **no wrong standard clears the floor at any carefulness**, and said it was
    asserted over the whole grid in the test suite rather than spot-checked. The grid
    assertion is what caught its failure: on the corrected corpus a two-of-three reviewer
    clears the floor at four of eight slip rates, topping out at 0.750 against a floor of
    0.650. A learner handed *those* targets would not do better ignoring them.

    The test was narrowed to the most-wrong standard, which still never clears, and a
    second test now asserts the exchange rate directly, since that is what this finding
    is actually about and it does not depend on where the floor happens to sit.

**The most wrong standard never clears the floor.** Every cell in the needs-1-of-3 row
sits below 0.650, including where the reviewer never slips at all.

**A correct standard tolerates a great deal of carelessness.** It clears the floor
through a 30% slip rate (0.685) and only fails at 40%. The exchange rate is still
lopsided, and slightly less so than previously measured: **one step of standard error
costs more than a 20% slip rate and less than a 30% one** (a two-of-three reviewer's 0.750
falls between the correct standard's 0.815 and 0.685), and two steps cost more than any slip rate measured up to
50%, since the needs-1-of-3 row never reaches even the correct standard's worst cell.

That is the quantitative form of a qualitative claim in the learning-from-noisy-labels
literature: that systematic annotator bias damages a model more than random
noise, because the errors are class-dependent and get learned rather than averaged
away. The direction reproduces on both corpora. The magnitude is what the exchange
rate above states and nothing more.

!!! warning "Two smaller claims here did not survive the corrected corpus"
    **A stated ratio of "roughly eight to one against the systematic error"** is
    withdrawn. It was never derived in the text from a cell in the grid, and no
    arithmetic over the current grid produces it. What the grid supports is the
    exchange rate: one step of standard error is worth 20 to 30 points of slip, two
    steps more than 50.

    **"Noise partially rescues a wrong standard"** is refuted. It rested on the
    needs-1-of-3 row climbing from 0.425 to 0.525 as slip rose to 50%. That row is now
    flat (0.475 at no slip, 0.465 at 50%, varying by 0.045 across the whole range with
    no trend) which is what a reviewer whose standard already ignores the rule should
    look like when noise is added to it. The correct reviewer still falls to 0.540 at
    50%, so the two rows still converge; they converge because the *correct* one
    degrades, not because the wrong one improves. The claim was reading a trend into
    eight cells that spanned a tenth of a point.

**What this means for a fleet.** Recruiting effort should go to establishing that
reviewers hold the right standard, not to keeping them attentive. The usual
annotation-quality apparatus (attention checks, redundancy, inter-rater agreement)
 measures carefulness, and every reviewer in the top two rows would pass all of it
while agreeing perfectly with themselves. Agreement is not correctness, and here it
is not even correlated with it.

!!! warning "What this does not measure"
    Target accuracy is a property of the review stream, not of a model trained on
    it. Whether a learner reproduces the reviewer's standard, or is pulled toward
    the world's rule by its own prior, needs an adapter trained on each reviewer's
    targets and evaluated against **both** the world and the teacher. That is
    [finding 10](10-inherited-standards.md). The reviewers here remain
    parameterised decision procedures, so every row bounds a mechanism and
    estimates no population.
