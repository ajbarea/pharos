---
description: We built a fleet in which everyone ignores the same kind of source. Choosing cases by disagreement then stops working, because no disagreement is left.
---

# 21. The corpus the audit policy cannot handle, built on purpose

We built a fleet in which everyone ignores the same kind of source. Choosing cases by disagreement then stops working, because no disagreement is left.

`scripts/measure_blind_spot.py`, `results/blind_spot.json`

[Finding 20](20-where-to-audit.md)
carried a scope condition: its policy ties the oracle *because* every wrong standard
measured to that point was a shifted escalation threshold, which keys on how much
evidence a task shows. Two reviewers differing on that axis disagree exactly on the
boundary items, so "the fleet is split" and "the fleet is wrong" were the same set by
construction. That is a property of the generator, not of the world. The honest way to
find out what the policy is worth is to remove it.

**A wrong standard of a different shape.** A reviewer who discounts a *channel* rather
than misjudging a quantity: they read every report and decline to credit the ones
arriving through one compartment. Nothing about them is noisy or inconsistent. PARTNER
is the channel, and the script now *refuses to run* on a channel too entangled with
difficulty: mean evidence 1.88 on tasks carrying PARTNER against 1.72 on tasks that
do not, where SENSOR is 2.00 against 0.48 and is rejected outright.

??? warning "Corrected 2026-08-05: the mechanism is anti-correlation, not orthogonality"
    This finding originally claimed the blind spot picks its slice "by provenance
    instead of by difficulty". That is wrong, and structurally so. Blinding only ever
    *removes* evidence and the rule needs 3 of 3, so a verdict can flip only on a task
    whose visible evidence was exactly 3, meaning the affected slice sits at
    $3.00$ mean evidence **for every compartment**, PARTNER and SENSOR alike. It is a
    difficulty stratum, and the easiest one.

    The old guard compared that affected mean to the corpus mean with a slack of 1.5
    against a gap that is always 1.25, so it could not fail, and passed for the very
    channel the text singled out as unusable. Prose calling it "asserted rather than
    trusted" described code that did not exist.

    What actually makes the experiment work is **anti-correlation**: the corrupted
    slice sits at the *opposite* difficulty extreme from the boundary items a threshold
    error hits, which is exactly why the fleet is otherwise unanimous there. That is
    both true and the stronger argument. The guard now tests the statistic that
    discriminates (evidence on tasks carrying the channel against tasks that do not)
     and rejects SENSOR, LIAISON and LEGAL while passing PARTNER.

A fleet-wide PARTNER blind spot changes **20 verdicts of 200, every one on a task
showing all three defining facts.** The corrupted slice is the *unambiguous* end of the
corpus: precisely where a threshold-shifted reviewer is always right, and where a
fleet is otherwise unanimous and correct.

!!! danger "Retracted 2026-08-05: the repair table below measured nothing being repaired"
    An independent review reproduced this artifact and checked it label by label.
    Agreement here is scored over *unanchored* tasks, which means anchoring a task the
    estimator gets **wrong** removes an error from the denominator and raises the score
    **without correcting anything**. Every "budget to repair" cell in the first published
    version of this finding was that artifact: at 7-of-9 blind with `margin` at 12
    items, the reported $0.9574$ is $180/188$ with **8 of the 20 corrupted labels still
    wrong**. Not one unanchored corrupted label is corrected here by any policy at any
    share.

    `repaired` now requires a label to have actually changed (`corrected > 0`), and
    under that definition **nothing in this finding repairs at all**: the threshold
    table is dashes end to end, which is the honest result. The claim that the oracle
    "still repairs the estimate at 12 items, so the tasks remain fixable" is
    **withdrawn**.

    The finding is unaffected, because it never rested on that table. The hit-rate
    collapse below is the result, and it is measured directly.

## The advantage does not degrade. It disappears at unanimity.

<!-- BEGIN GENERATED: blind-spot -->
| Blind of 9 | `uniform` | `margin` | `posterior` | `consensus` | `channel` | `oracle` |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | -- | -- | -- | -- | -- | -- |
| 3 | -- | -- | -- | -- | -- | -- |
| 5 | -- | -- | -- | -- | -- | -- |
| 7 | -- | -- | -- | -- | -- | -- |
| 8 | -- | -- | -- | -- | -- | -- |
| 9 | -- | -- | -- | -- | -- | -- |

Audited items needed to repair; `--` is not reached within 95. Below: the share of a 20-item audit landing on a genuinely corrupted task.

| Blind of 9 | `uniform` | `margin` | `posterior` | `consensus` | `channel` | `oracle` |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 7 | 0.10 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 |
| 8 | 0.10 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 |
| 9 | 0.10 | 0.15 | 0.20 | 0.15 | 1.00 | 1.00 |
<!-- END GENERATED: blind-spot -->

While a sighted minority remains, at seven and eight of nine, the corrupted tasks still
draw dissent and `margin` still finds them: **every one of its twenty picks lands on a
corrupted task**, and it repairs where uniform never does inside the sweep. At nine of
nine the signal does not weaken, it ceases to exist (there is nobody left to
disagree) and `margin`'s hit rate falls to **0.15**, next to uniform's 0.10. Chance.

**The oracle is unaffected in the only respect that is measured here: it still selects
corrupted tasks at 1.00 while every deployable policy falls to chance.** That is what
makes this a *policy* failure rather than a hard case: the corrupted items remain
perfectly identifiable to something that can see the answer, and become invisible to
everything that cannot. What is gone is the observable, not the tasks.

Whether those tasks are *fixable* by anchoring is not something this experiment shows,
and an earlier version of this paragraph claimed it was. See the retraction above.

!!! note "The prediction was half right, and the half it got wrong matters"
    The script predicted the advantage would be lost **and then invert**: that
    uniform would start beating the targeted policy. The advantage is lost, abruptly and
    exactly at unanimity as predicted. It does not invert: at nine of nine both policies
    fail, and `margin` sits a hair above uniform rather than below it.

    "Both failed" and "the targeted policy did worse" are different claims, and the
    first version of this script reported them with one boolean that called the former
    an inversion. The artifact now records a three-valued verdict. That is the same
    two-valued-API failure this repository has already had decide a finding once.

!!! danger "What this costs finding 20, stated plainly"
    Finding 20's advice (audit where the fleet splits) is **safe only inside its
    stated condition**, and this is what falling outside it looks like: not graceful
    degradation, but a policy that scores at chance while an oracle on the same data
    scores perfectly. A deployment cannot tell from the inside which regime it is in,
    because the observable that would distinguish them is the one that has vanished.

    The transferable version is therefore a *pair*: audit where the fleet splits, and
    separately maintain some source of exogenous ground truth that does not depend on
    the fleet disagreeing with itself. A shared blind spot in a fleet trained by one
    pipeline is not an exotic hypothetical: it is
    [finding 16](16-shared-habits.md)'s
    house-style correlation taken to its limit.

!!! warning "A confound found while building this, and worth naming"
    The first run measured nothing at all, and reported success while doing it. Blinding
    a compartment selects tasks *carrying* that compartment, and carrying a compartment
    is what makes a task unreleasable, so under the fail-closed default every affected
    task was escalated on disclosure grounds, contributed no verdict, and the blind spot
    reached the aggregator on exactly zero tasks. The blind spot was perfectly correlated
    with the release gate.

    Running the fleet under
    [finding 2](02-sharing-ruling.md)'s compartment-shedding
    ruling puts all 200 tasks in the stream and all 20 corrupted verdicts with them.
    That two independent mechanisms keyed on the same field is exactly the kind of thing
    a generated benchmark hides until something is measured against it.
