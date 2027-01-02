---
description: An agent trained on a reviewer's answers learns that reviewer's rule, mistakes included. It copies a wrong rule almost exactly. When the rule is right and the reviewer sometimes slips, the agent usually makes fewer of those mistakes than the reviewer did.
---

# 10. A fleet learns its analyst's standard, not the world's

An agent trained on a reviewer's answers learns that reviewer's rule, mistakes included. It copies a wrong rule almost exactly. When the rule is right and the reviewer sometimes slips, the agent usually makes fewer of those mistakes than the reviewer did.

<!-- BEGIN GENERATED: agent-copies-reviewer -->
<figure class="chart chart-dots">
<p class="chart-title">How often the reviewer is right, and the agent it trained</p>
<p class="key"><span class="k-ring">reviewer</span> <span class="k-dot">agent</span> <span class="k-floor">always answering routine, 69%</span></p>
<ul class="rows">
<li class="head"><span></span><span></span><span class="value"><small>reviewer</small><small>agent</small></span></li>
<li><span class="name">Follows the right rule</span><span class="track" style="--floor:69.00%"><i class="span" style="left:99.67%;width:0.33%"></i><i class="dot ring-dot" style="left:100.00%"></i><i class="dot" style="left:99.67%"></i></span><span class="value"><b>100%</b> <b>>99%</b></span></li>
<li><span class="name">Right rule, but slips</span><span class="track" style="--floor:69.00%"><i class="span" style="left:85.53%;width:4.14%"></i><i class="dot ring-dot" style="left:85.53%"></i><i class="dot" style="left:89.67%"></i></span><span class="value"><b>86%</b> <b>90%</b></span></li>
<li><span class="name">Asks for 2 signs, not 3</span><span class="track" style="--floor:69.00%"><i class="span" style="left:69.33%;width:0.76%"></i><i class="dot ring-dot" style="left:70.09%"></i><i class="dot" style="left:69.33%"></i></span><span class="value"><b>70%</b> <b>69%</b></span></li>
<li><span class="name">Asks for 1 sign, not 3</span><span class="track" style="--floor:69.00%"><i class="span" style="left:44.65%;width:2.02%"></i><i class="dot ring-dot" style="left:44.65%"></i><i class="dot" style="left:46.67%"></i></span><span class="value"><b>45%</b> <b>47%</b></span></li>
</ul>
<figcaption>Share of right answers. Each agent was scored on 600 cases it had not seen. The reviewers are simulated.</figcaption>
</figure>
<!-- END GENERATED: agent-copies-reviewer -->

`scripts/train_adapter.py --reviewer`, `cluster/review-adapter.sbatch`,
`results/review_adapter-*.json`

Finding 6 trained an adapter on the generator's ground truth and reached F1 1.000,
which settled capability. Finding 8 then showed a reviewer's target stream can be
systematically wrong and that no amount of carefulness repairs it. Neither said what
a *model* does with such targets. This does.

Four LoRA adapters on Qwen2.5-3B-Instruct, A100-40GB, 1,140 training tuples each,
identical except for who labelled them. Every adapter is scored twice on the same 600
held-out tasks and the same decode: once against the world, once against **its own
teacher's answers**.

<!-- BEGIN GENERATED: teacher-inheritance -->
| Teacher | Standard | Targets matching world | Adapter vs **world** | Adapter vs **teacher** | Inherited error |
| --- | --- | --- | --- | --- | --- |
| by-the-book | 3 of 3 | 1.0000 | 0.9967 | 0.9967 | -0.0033 |
| inattentive | 3 of 3, slips 15% | 0.8553 | 0.8967 | 0.7817 | +0.0414 |
| two-of-three | 2 of 3 | 0.7009 | 0.6933 | 0.9750 | -0.0076 |
| any-one | 1 of 3 | 0.4465 | 0.4667 | 1.0000 | +0.0202 |

Accuracy on 600 held-out tasks, 1140 training tuples per adapter. The last column is the adapter's agreement with the world minus its teacher's: near zero means the adapter reproduced its teacher's error rate rather than diluting it.
<!-- END GENERATED: teacher-inheritance -->

Accuracy on **600** held-out tasks whose events are disjoint from training. The base
model scores accuracy 0.320 with 82 of 600 answers unparsable, so every row is a large
gain over not training at all. The last column is the adapter's agreement with the
world minus its teacher's, and it is the cleanest statement of the finding.

**A wrong standard is inherited almost exactly.** The two systematically-wrong
teachers hand over their error rate to within **0.008 and 0.020**: a teacher whose
targets agree with the world on 0.701 produces an adapter agreeing on 0.693, and one
at 0.447 produces 0.467. The adapter did not partially absorb the reviewer's rule or
average it against its prior; it learned "two of three" and "one of three" and now
agrees with the world exactly as much as that rule does. This is the concrete form of
what the noisy-annotation literature calls absorbing an unreliable annotator's errors
into the parameters, and at 600 tasks the correspondence is close enough to read as an
identity rather than a tendency.

**Random error is filtered; systematic error is not.** The contrast is the finding,
and the careless teacher is the only row that breaks the inheritance pattern. It slips
15% of the time, its targets match the world on 0.855, and its adapter matches the
world on 0.897 while matching the teacher on only 0.782. It tracks the underlying rule
more closely than the teacher that taught it. Given a consistent wrong rule instead,
the adapter became that rule.

??? warning "Bought 2026-08-01, corrected 2026-12-23: the margin was the wrong subtraction"
    This was the one claim here the [power analysis](test-sizes.md)
    priced as unresolvable at 60 tasks, so it was run again at 600. This box then quoted
    0.083 at 60 tasks and 0.115 at 600 as the careless adapter's lead over its teacher.
    Those are the distance between the adapter's own two scores, against the world and
    against its teacher's answers. The lead is the adapter's score against the world
    minus the teacher's.

    In the run tabled above that is 0.8967 against 0.8553, a gap of **0.041**. The
    half-width on the difference is 0.032 (600 tasks for the adapter, 1,140 targets for
    the teacher), so the direction holds.

    The power table's row comes from another run of the same policy, `t3s0.15` in the
    [24-teacher grid](#at-fleet-scale-24-teachers-both-axes-crossed): 0.923 against
    0.864, a gap of 0.059. The table uses a stricter rule, 0.075 at this size, and marks
    it unresolved. The 0.041 here would not pass that rule either. So the sign is
    supported in both runs, and the size of the lead is not settled.

So the two error types finding 8 separated at the level of the target stream stay
separated after training. Carelessness is partly repaired by learning, by about four
points. **Wrongness is preserved by it** to within two points, which is the more
unsettling half of the result: there is no dilution, no regression toward the model's
prior, and nothing in the training signal that notices the rule is wrong.

??? warning "Corrected 2026-08-06: the inheritance was tighter on the page than in the data"
    Both tables above were hand-typed and every row had drifted. One drift carried the
    finding's headline: the page said the two systematically-wrong teachers hand over
    their error rate *"to within 0.002 and 0.001"*. The artifacts say **0.008 and
    0.020**: an order of magnitude larger, and the claim that inheritance is an
    *identity* rests on exactly that gap being small.

    The conclusion survives, because two points of slack across a 600-task evaluation
    is still inheritance rather than dilution, and the direction is unchanged. But
    "to within 0.002" was a stronger sentence than anything measured supported, and it
    was the sentence a reader would quote. Both tables are generated now.

**What this means for the design.** The premise is that a fleet learns analytic
tradecraft from analyst decisions. It does, exactly, faithfully, and without any
check on whether the tradecraft is correct. Personalization works as specified, and
that *is* the risk: an over-escalating analyst produces an over-escalating agent, and
over-escalation is what every model in
[finding 3b](03b-over-escalation.md) already
does. The mitigation is not more data. It is annotator-reliability weighting, which
needs annotator identity retained through training: something Pharos has by
construction and most annotation pipelines discard.

**It survives a corpus the adapter has never seen any part of.** The result above
evaluates on held-out *events* from the same corpus. A stronger test evaluates on a
different corpus instantiation entirely, sharing no events, no vessels and no
renderings, which is what contamination-resistance guidance asks of a benchmark.
Repeating the sweep with the evaluation drawn from seed 101 (2h54m, same A100):

<!-- BEGIN GENERATED: teacher-inheritance-xseed -->
| Teacher | Standard | Targets matching world | Adapter vs **world** | Adapter vs **teacher** | Inherited error |
| --- | --- | --- | --- | --- | --- |
| by-the-book | 3 of 3 | 1.0000 | 0.9917 | 0.9917 | -0.0083 |
| inattentive | 3 of 3, slips 15% | 0.8575 | 0.9483 | 0.8233 | +0.0908 |
| two-of-three | 2 of 3 | 0.7046 | 0.7033 | 0.9983 | -0.0013 |
| any-one | 1 of 3 | 0.4534 | 0.4650 | 1.0000 | +0.0116 |

Accuracy on 600 held-out tasks, 1740 training tuples per adapter. The last column is the adapter's agreement with the world minus its teacher's: near zero means the adapter reproduced its teacher's error rate rather than diluting it.
<!-- END GENERATED: teacher-inheritance-xseed -->

Both conclusions hold on a corpus with zero overlap. The systematically wrong teachers
are still tracked closely, now within about one point rather than two, and
the careless teacher is still the only one clearly improved upon: its adapter matches
the world on 0.9483 where the teacher's own targets match it on 0.8575, a gap of 0.091
against a difference half-width of 0.025.

!!! warning "Do not read the two tables as a controlled comparison"
    The cross-corpus run trained on **1,740** tuples where the same-corpus run trained
    on **1,140**. That is not an oversight in either run but a consequence of the
    design: when evaluation comes from a different corpus, nothing has to be held out
    of the training one. So the differences *between* the tables, the filtering effect
    growing from +0.041 to +0.091 and the inheritance tightening from two points to
    one, are confounded with 53% more training data and cannot be attributed to
    cross-corpus evaluation. What each table supports on its own is the same pair of
    conclusions, which is the claim being made.

## At fleet scale: 24 teachers, both axes crossed

`scripts/measure_teacher_fleet.py`, `results/teacher_fleet.json`

Four teachers is four case studies, and two of the three claims above are ones four
points cannot separate: the named teachers vary standard *and* carefulness together, so
"systematic" and "random" are never independently manipulated. The grid crosses three
escalation thresholds with eight slip rates and trains all 24, one A100 job per point.
It also runs on the **corrected** generator, so it is directly comparable with every
other finding here.

<!-- BEGIN GENERATED: teacher-fleet -->
| Teacher | Targets vs world | Adapter vs **world** | Adapter vs **teacher** | Ceiling `1-s` | Inherited |
| --- | --- | --- | --- | --- | --- |
| `t1s0` † | 0.447 | 0.467 | 1.000 | 1.000 | +0.020 |
| `t1s0.05` † | 0.457 | 0.465 | 0.923 | 0.950 | +0.008 |
| `t1s0.1` † | 0.454 | 0.467 | 0.918 | 0.900 | +0.012 |
| `t1s0.15` † | 0.468 | 0.388 | 0.793 | 0.850 | -0.079 |
| `t1s0.2` † | 0.446 | 0.435 | 0.773 | 0.800 | -0.011 |
| `t1s0.3` † | 0.475 | 0.310 | 0.640 | 0.700 | -0.165 |
| `t1s0.4` † | 0.482 | 0.390 | 0.562 | 0.600 | -0.092 |
| `t1s0.5` † | 0.484 | 0.310 | 0.473 | 0.500 | -0.174 |
| `t2s0` | 0.701 | 0.702 | 0.990 | 1.000 | +0.001 |
| `t2s0.05` | 0.696 | 0.702 | 0.940 | 0.950 | +0.006 |
| `t2s0.1` | 0.651 | 0.693 | 0.867 | 0.900 | +0.042 |
| `t2s0.15` | 0.639 | 0.692 | 0.805 | 0.850 | +0.053 |
| `t2s0.2` | 0.627 | 0.715 | 0.775 | 0.800 | +0.088 |
| `t2s0.3` † | 0.599 | 0.680 | 0.640 | 0.700 | +0.081 |
| `t2s0.4` † | 0.551 | 0.600 | 0.538 | 0.600 | +0.049 |
| `t2s0.5` † | 0.500 | 0.328 | 0.503 | 0.500 | -0.172 |
| `t3s0` | 1.000 | 0.997 | 0.997 | 1.000 | -0.003 |
| `t3s0.05` | 0.947 | 0.982 | 0.945 | 0.950 | +0.034 |
| `t3s0.1` | 0.910 | 0.960 | 0.853 | 0.900 | +0.050 |
| `t3s0.15` | 0.864 | 0.923 | 0.787 | 0.850 | +0.059 |
| `t3s0.2` | 0.804 | 0.920 | 0.733 | 0.800 | +0.116 |
| `t3s0.3` | 0.723 | 0.835 | 0.622 | 0.700 | +0.112 |
| `t3s0.4` | 0.595 | 0.722 | 0.548 | 0.600 | +0.127 |
| `t3s0.5` † | 0.492 | 0.360 | 0.503 | 0.500 | -0.132 |

† marks the 12 adapters the validity check refuses, for accuracy beneath the majority floor or for recall bought with more false positives than true ones.

| Threshold | n | Median inherited | Beat their teacher | Quotable |
| --- | --- | --- | --- | --- |
| 1 | 8 | -0.0449 | 2 | 0 |
| 2 | 8 | +0.0458 | 5 | 5 |
| 3 | 8 | +0.0549 | 6 | 7 |
<!-- END GENERATED: teacher-fleet -->

**The two conclusions survive, and one number does not.** Teachers who never slip hand
their disagreement over at a median of **+0.0008**: the inheritance claim, now on
three independent points rather than two. Teachers who do slip are improved upon at a
median of **+0.034**, with **12 of 21** adapters ending closer to the world than the
teacher that taught them. What does not survive is "close enough to read as an
identity": across 24 teachers, adapter-teacher agreement runs from 1.000 down to 0.473
with a median of 0.781. Four teachers could not have distinguished a tendency from an
identity, and the grid does.

**The apparent decay is a ceiling, not a failure to inherit.** A teacher slipping at
rate *s* disagrees with its own rule that often, so an adapter that had learned the
rule *perfectly* would still match those labels only `1-s` of the time. Measured
against that bound the residual has median **-0.030** and never exceeds 0.078 in
magnitude. Equivalently, in **20 of 24** cases the adapter agrees with its teacher more
closely than the teacher agrees with *itself* on a second pass, by a median of 0.041.
The adapter learns the teacher's rule with the teacher's noise averaged out: what the
weak-to-strong literature calls convergence to the *posterior mean* teacher rather than
to any individual one ([Xu et al. 2025](https://arxiv.org/abs/2505.24313)).

**Whether the fleet helps depends on which error the teacher makes.** Conditioning on the threshold instead of the slip rate splits the grid cleanly: see the second table above.

Training denoises a teacher who is right and careless. It cannot rescue a teacher who
is careful and wrong, and where the standard *itself* is the error, more of it hurts.
A fleet-wide average would report a net gain and hide this entirely.

!!! danger "Agreement with the analyst is not an acceptance criterion"
    `t1s0` reproduces its teacher at **1.000** (perfect fidelity, the best score in
    the table) while agreeing with the world on **0.467**, below the 0.690 obtainable
    by answering ROUTINE to everything. The validity check refuses it on both
    counts. An operator holding only the fidelity column would have shipped a model
    indistinguishable from a stub.

    It is not an isolated row: **three** adapters reproduce their teacher above 0.9
    and are refused, and half the grid is refused on the same grounds.

    This is the governance consequence of the whole section. Fidelity to the teacher
    and usefulness to the mission are separate measurements, and only one of them can
    be an acceptance gate.

!!! note "What this does not settle"
    One model, single-pass evaluation. Size and contamination are settled: 24 teachers
    crossing both axes, 600-task contrasts, and both conclusions surviving a corpus
    with no shared events. The teachers are parameterised decision procedures, so this
    bounds a mechanism and estimates nothing about human analysts. One model is the
    real limit: that a 3B Qwen inherits a wrong rule this exactly says nothing yet
    about whether a larger model or a different task shape would.
