---
description: A fleet can set aside odd answers by comparing them, without knowing who sent them. With nine analysts that stops working, all at once, when five of them hold the same wrong rule.
---

# 12. Reliability cannot be estimated without identity where it matters

A fleet can set aside odd answers by comparing them, without knowing who sent them. With nine analysts that stops working, all at once, when five of them hold the same wrong rule.

<!-- BEGIN GENERATED: majority-cliff -->
<figure class="chart chart-columns">
<p class="chart-title">How often the fleet's vote is right</p>
<ol class="columns">
<li class="under" style="--h:1.0"><i></i><b>100%</b><span>0</span></li>
<li class="under same" style="--h:1.0"><i></i><b>100%</b><span>1</span></li>
<li class="under same" style="--h:1.0"><i></i><b>100%</b><span>2</span></li>
<li class="under same" style="--h:1.0"><i></i><b>100%</b><span>3</span></li>
<li class="under same" style="--h:1.0"><i></i><b>100%</b><span>4</span></li>
<li class="over" style="--h:0.6598"><i></i><b>66%</b><span>5</span></li>
<li class="over same" style="--h:0.6598"><i></i><b>66%</b><span>6</span></li>
<li class="over same" style="--h:0.6598"><i></i><b>66%</b><span>7</span></li>
<li class="over same" style="--h:0.6598"><i></i><b>66%</b><span>8</span></li>
<li class="over same" style="--h:0.6598"><i></i><b>66%</b><span>9</span></li>
</ol>
<figcaption>Number of analysts with the same wrong rule, out of 9. The vote is scored on 97 of one corpus's 200 cases. Every analyst passed the others up to an authority, so those got no vote.</figcaption>
</figure>
<!-- END GENERATED: majority-cliff -->

`scripts/measure_consensus_reliability.py`, `results/consensus_reliability.json`

[Finding 10](10-inherited-standards.md) and
[finding 11](11-stream-leak.md)
point in opposite directions, and the conflict is not rhetorical. A learner acquires
its teacher's standard exactly, so the mitigation is annotator-reliability weighting,
which needs contributor identity retained through training. But contributor identity
is what makes a fleet's contributions attributable to a person, and pooling
contributors is the only control that removes that leak at no cost in volume. One
wants identity; the other wants none.

The obvious reconciliation is to estimate reliability from **agreement among
contributions on the same task**, which needs no identity at all. Several analysts
reach the same task, so a contribution that disagrees with its task's consensus could
be discounted without anyone knowing who sent it. This measures whether that works.

Nine analysts, 200 tasks, sweeping how many hold a wrong standard. Three aggregation
strategies: pool everything; drop contributors whose own agreement with the world is
low (**needs identity**, and is an oracle rather than a method, since it is handed the
answer it would have to estimate); or take each task's majority verdict (**needs no
identity**).

<!-- BEGIN GENERATED: consensus-grid -->
| Wrong standard | Unweighted | Oracle (identity + truth) | Consensus | **Dawid-Skene** |
| --- | --- | --- | --- | --- |
| 0 of 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 of 9 | 0.962 | 1.000 | 1.000 | 1.000 |
| 2 of 9 | 0.924 | 1.000 | 1.000 | 1.000 |
| 3 of 9 | 0.887 | 1.000 | 1.000 | 1.000 |
| 4 of 9 | 0.849 | 1.000 | 1.000 | 1.000 |
| **5 of 9** | 0.811 | **1.000** | **0.660** | **0.660** |
| 6 of 9 | 0.773 | 1.000 | 0.660 | 0.660 |
| 7 of 9 | 0.735 | 1.000 | 0.660 | 0.660 |
| 8 of 9 | 0.698 | 1.000 | 0.660 | 0.660 |
| 9 of 9 | 0.660 | none | 0.660 | 0.660 |

Consensus and Dawid-Skene are scored on 97 of the 200 tasks. Every analyst escalated the others, so those have no verdict to combine.
<!-- END GENERATED: consensus-grid -->

**It is a cliff, not a curve, and it sits exactly at the majority crossing.** Up to 4
of 9, consensus is worth precisely as much as knowing who everyone is. At 5 of 9 it
collapses to 0.660, which is not a degraded score but *the wrong standard's own
agreement with the world*: the bottom row is the same number, because a fleet that is
entirely wrong and a fleet that is merely mostly wrong return the same rule. Past the
crossing, consensus returns the wrong rule intact and with full confidence.

The [fleet sweep](16-shared-habits.md)
shows both properties are structural: across fleets of 5 to 51 the cliff lands at the
majority threshold every time and the value it lands on is 0.660 every time.

**The canonical estimator falls off the same cliff, to the same value.** Dawid and
Skene (1979) infer per-contributor error rates and true labels jointly by EM, using no
ground truth, and surveys of truth inference report it beating majority voting. Here it
matches majority voting exactly at every composition here, collapse included, at
this fleet size, which the sweep above qualifies: from fifteen contributors it gains one
step of margin before falling. The mechanism
is pinned in `tests/test_inference.py`: EM started from the majority vote is drawn
toward whatever the majority believes, so once most contributors hold the wrong
standard it concludes the correct minority *are* the unreliable ones. It rates them
below the wrong majority, inverts the labels, and emits no signal that anything went
wrong.

That row matters more than the majority-vote one. An earlier version of this finding
compared only against a plain vote, which made "reliability cannot be estimated" a claim
about the weakest available estimator. It is now a claim about the strongest one in
standard use.

The 9-of-9 row reports the oracle as **none** rather than 0.000. With every
contributor below the floor it drops all of them, and an empty stream is an absence of
evidence rather than a perfectly wrong answer. Scoring it 0.000 would say the
identity-based control failed, where what it did was correctly refuse everything.

**Why this is a negative result and not a reassurance.** The identity-free method
works exactly in the regime where you do not need it, and fails exactly in the regime
where you do. Two findings here say that regime is the realistic one:
[finding 3b](03b-over-escalation.md) found
over-escalation in **every** model tested, and
[finding 8](08-wrong-or-careless.md) found that
agreement is not correctness and that a careful, self-consistent, mutually-agreeing
set of reviewers can be uniformly wrong. A fleet of model-assisted analysts is
precisely the population in which a wrong standard can hold the majority. There,
consensus does not merely fail to help; it certifies the error.

So the conflict between findings 10 and 11 stands. It is not resolvable by pooling,
and this measurement closes the cheapest escape from it rather than opening one.

!!! note "What this does not settle"
    One wrong standard (needing 2 of 3 rather than 3 of 3), one fleet size, one
    corpus. The oracle is a bound and not a candidate method: a real reliability
    estimator has to infer what this one is told. Dawid-Skene is canonical but not the only
    estimator; LFC and BCC lead on nominal data in Zheng et al.'s survey and neither is
    tested here. What no agreement-based method escapes is the crossing itself, since
    past it the wrong standard is what the agreement is *about*, and that argument
    covers the untested ones. What would genuinely resolve the conflict is a reliability
    estimate computed *under* secure aggregation rather than one recovered from
    pooled outputs, and that is not measured here.
