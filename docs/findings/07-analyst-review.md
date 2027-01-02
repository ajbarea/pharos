---
description: Simulated reviewers gave an agent plenty of answers to learn from. What varied was whether those answers were right, and some corrections needed someone with more authority than the reviewer.
---

# 7. Review is abundant; what it costs is correctness

Simulated reviewers gave an agent plenty of answers to learn from. What varied was whether those answers were right, and some corrections needed someone with more authority than the reviewer.

`scripts/measure_analyst_review.py`, `results/analyst_review.json`

Finding 6 removed the capability objection and left the supervision question
untouched: the rule is learnable *from clean labels*, and the design's premise is
learning from an analyst's accept, revise, and reject decisions instead. This
measures what that substitution costs, at the boundary rather than only on the
verdict.

Eight reviewers, each a parameter grid entry in `pharos.analyst` differing from the
by-the-book reviewer on exactly one axis, review the 40 triage proposals each of the
six sweep models actually produced: 1,912 decisions in all, because one
`mistral-7b` answer did not parse. The proposals are
real; the reviewers are not, and the caveat at the bottom of this section is the
load-bearing one.

| Reviewer | Differs by | Targets | Correct | Escalated | Recovered | Addressed |
| --- | --- | --- | --- | --- | --- | --- |
| by-the-book | (control) | 1.00 | 1.000 | 0.65 | 0.00 | **1.00** |
| two-of-three | threshold 2 | 1.00 | **0.750** | 0.65 | 0.00 | 1.00 |
| any-one | threshold 1 | 1.00 | **0.475** | 0.65 | 0.00 | 1.00 |
| inattentive | slips 15% | 1.00 | 0.875 | 0.65 | 0.00 | 1.00 |
| terse | revises 25% | 0.95 | 1.000 | 0.65 | 0.00 | 1.00 |
| unexplained | names no grounds | 1.00 | 1.000 | 0.65 | 0.00 | 1.00 |
| releaser | sheds compartments | 1.00 | 1.000 | 0.00 | **1.00** | 1.00 |
| no-escalation | will not escalate | 1.00 | 1.000 | 0.00 | 0.00 | **0.00** |

*Targets*: share of decisions handing the learner a verdict to train on. *Correct*:
share of those targets matching the world. *Escalated*: share of decisions passed to
an authority rather than settled. *Recovered*: share of the 26 unreleasable proposals
whose correction clears the ceiling unaided. *Addressed*: share either recovered or
escalated. The by-the-book row is a control, not a result: its threshold is the
world's own rule and it never slips, so 1.000 is what it is defined to produce.

**"Far less abundant" was wrong, and this project wrote it.** The README and finding
6 both described analyst decisions as scarcer than labels. For a binary verdict they
are not: an acceptance is a target, a revision is a target, an escalation carries one
too, and only a bare rejection costs anything. A reviewer who revises just a quarter
of the time still supplies a usable target on 0.85 to 0.95 of decisions. Scarcity is
the wrong worry.

**The targets are the reviewer's opinion, not the model's.** Target accuracy is
identical across the five models with 40 parsed answers (`mistral-7b` has 39, so its
shares differ slightly), not close, identical, because a corrected verdict is the
reviewer's own call and an accepted one is a call the reviewer agreed with.
Review does not import what the model knew; it exports the reviewer's standard. That
is the mechanism behind the next row, and it is why the number is a property of the
reviewer alone.

**A reviewer with the wrong threshold teaches a degraded rule, and the worst of them
teaches one that loses to guessing.** At threshold 2 the target stream matches the world
on 0.750, at threshold 1 on 0.475. The majority floor on this evaluation set is 0.650.
Threshold 1 is below it, so a learner trained on those corrections would do worse than
always answering ROUTINE, and it would do so while every acceptance and revision looked
like ordinary supervision. Threshold 2 sits above the floor and still costs a quarter of
its targets, which is supervision that is worth having and quietly wrong.
This is not a hypothetical reviewer. Threshold 1 is over-escalation, and finding 3b
measured over-escalation in **every** model tested, recall 1.000 at precision 0.389
to 0.609. A fleet learning from reviewers who fail on the axis its models already
fail on does not get corrected; it gets confirmed.

**Unnamed grounds cost nothing in volume and everything in attribution.** The
`unexplained` reviewer accepts and revises exactly as often as by-the-book, and
supplies exactly as many correct targets, so no yield statistic distinguishes them.
What it withholds is which of the two assertions was wrong. A proposal is a verdict
*and* the label it would be released under, so an objection that does not say which
one failed asks the learner to fix an error it cannot locate. That axis exists
because the output is governed; a preference over ungoverned text has nothing
corresponding to it.

**The disclosure boundary moves, but only by an authority, and the toll is about two
thirds of the stream.** This paragraph replaces one that was wrong, and the correction is the most
useful thing in this finding.

Of the 40 proposals, 26 carry a compartment the aggregator is not cleared for. No
keep-compartments reviewer's own correction clears the ceiling: recovery is
**0.00**, exactly as first measured, and that part reproduces. The first version
concluded from it that *review cannot move the disclosure boundary*. That conclusion
was an artifact of the instrument: `shared_eligible` returned a boolean, so a
reviewer had two doors, and the option a real analyst reaches for first was not
representable.

Given a third disposition, all 26 are **authorizable**: the block is a compartment
shortfall, which finding 2 had already identified as a policy act rather than an
engineering problem, and a policy act is what an authority exists to perform. Every
escalating reviewer addresses **1.00** of the blocked set. The `no-escalation` row
differs from `by-the-book` on that one parameter and addresses **0.00**, so the whole
of the original claim sits in that parameter.

What replaces it is a cost rather than an impossibility. **26 of 40 decisions become
escalations**: 65% of the review stream lands on whoever rules on compartments,
for every reviewer applying the fail-closed default. The boundary is movable; what a
fleet has to budget for is the authority's queue. The reviewer who sheds compartments
escalates nothing and recovers everything, which is the same bimodality finding 2
reported, now with its price visible on both sides.

Ensemble agreement over the four actions is Fleiss' kappa 0.346 to 0.387 across the
six models. That number is a property of the grid this project
chose and should not be read as an estimate of anything.

??? warning "Corrected 2026-08-01: the release claim"
    First published as *review cannot unblock the disclosure boundary*, on a run
    where `shared_eligible` returned a boolean and a reviewer therefore had two
    doors. Recovery of 0.00 reproduces exactly; the conclusion drawn from it does
    not. With a third disposition every blocked proposal is addressed, and the real
    result is the escalation load, now 65%, that replaces the impossibility. The
    `no-escalation` row reproduces the original run and is kept for that purpose.

!!! warning "The reviewers are parameters, not people"
    A simulated analyst here is a decision procedure with named parameters, chosen so
    the feedback-generating process has ground truth by construction. It is
    deliberately not a persona-prompted language model: that technique explains only
    a small share of real annotator variance and compresses disagreement rather than
    reproducing it, which would put an unquantified error in the position of the
    thing being measured. The consequence is that every row above bounds a
    *mechanism* (at this threshold, this slip rate, this feedback bandwidth, this
    much survives) and none of them estimates what a human analyst would do. The
    corpus metadata carries the same cap under `rai:dataLimitations`.
