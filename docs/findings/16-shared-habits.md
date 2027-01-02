---
description: Voting looks safe if analysts make their mistakes independently. If they all share one training and its mistakes, a wrong majority becomes far more likely, most of all when mistakes are rare.
---

# 16. The cliff is safe only because the fleets were drawn independently

Voting looks safe if analysts make their mistakes independently. If they all share one training and its mistakes, a wrong majority becomes far more likely, most of all when mistakes are rare.

`scripts/measure_correlated_fleets.py`, `results/correlated_fleets.json`

[Finding 12](12-majority-cliff.md)
swept the number of wrong analysts as a free parameter and found a cliff at the
majority crossing. That answers "what happens at 5 of 9" and leaves the question a
deployment actually faces untouched: **how often does a fleet end up there?**

Every fleet measured in this repository has been drawn i.i.d. Nothing enforces that,
and it is the most favourable assumption available. Analysts share a training pipeline,
inherit a house style, and are corrected by the same supervisors, so a wrong standard
propagates through a cohort rather than appearing independently in each person.

Three structures, all with the *same* expected error rate, differing only in how it is
distributed. P(wrong majority) is exact, from a binomial over schools rather than over
people. Expected agreement composes that exact probability with agreements measured on
real fleets through the real pipeline.

| Population error rate | Independent | Three schools | One culture | Understatement |
| --- | --- | --- | --- | --- |
| **0.1** | **0.001** | 0.028 | **0.100** | **112×** |
| 0.2 | 0.020 | 0.104 | 0.200 | 10.2× |
| 0.3 | 0.099 | 0.216 | 0.300 | 3.0× |
| 0.4 | 0.267 | 0.352 | 0.400 | 1.5× |
| 0.5 | 0.500 | 0.500 | 0.500 | 1.0× |

**The understatement is largest exactly where a deployment would cite it for
reassurance.** At a 10% population error rate, independence says one fleet in a
thousand crosses the majority; a single shared training culture says one in ten. That
is the regime where a designer would say "a wrong majority essentially cannot happen",
and it is the regime where the assumption is off by two orders of magnitude. By the
time the rates converge, at 0.5, the reassurance was worthless anyway.

Expected agreement follows: 1.000 against 0.964 at a 10% error rate, 0.993 against
0.927 at 20%. Dawid-Skene tracks consensus exactly in every cell, which independently
reproduces finding 12's central result on a different fleet distribution.

!!! success "The 112x is a floor, and it grows with the fleet"
    Fleet size is swept here for the same reason it is swept in
    [finding 17](17-hard-or-wrong.md):
    nine was not chosen on principle. P(wrong majority), independent against one
    culture:

    | Fleet | rate 0.1: independent (exact) | one culture | understatement | rate 0.3: independent | one culture | understatement |
    | --- | --- | --- | --- | --- | --- | --- |
    | 5 | 8.56e-03 | 0.100 | 12x | 0.163 | 0.300 | 2x |
    | **9** (committed) | 8.91e-04 | 0.100 | **112x** | 0.099 | 0.300 | 3x |
    | 15 | 3.36e-05 | 0.100 | **2,974x** | 0.050 | 0.300 | 6x |
    | 25 | 1.62e-07 | 0.100 | **616,966x** | 0.018 | 0.300 | 17x |
    | 51 | 1.98e-13 | 0.100 | **5.0e11x** | 0.001 | 0.300 | **214x** |

    **The understatement grows monotonically with fleet size, at every rate.** The
    mechanism is not subtle: independent draws concentrate as the fleet grows, so
    P(wrong majority) falls toward zero, while a shared culture is a single coin
    whatever the headcount.

    ??? warning "Corrected 2026-08-05: these were published as "unbounded", and they are not"
        The three widest fleets carried `unbounded` here, on the stated grounds that
        the independent probability "rounds to zero at three decimals and the ratio
        stops being finite". It does not stop being finite: the *display* rounded to
        zero and the artifact divided by that rounded value, so the ratio was recorded
        as null. The same rounding put 111.1 in the artifact where the exact binomial
        gives 112.2, which is the value the prose had already been corrected to.

        `measure_fleet_sensitivity.py` now computes the ratio from the exact binomial
        and records `exact_independent` beside the rounded rate. The corrected numbers
        are larger than the claim they replace, and they make the argument stronger
        rather than weaker: an understatement of 616,966x at 25 analysts is a sharper
        statement than "unbounded", which reads as a limit artifact and invites exactly
        the dismissal it deserved.

    So the reported 112x is not the headline number, it is the **smallest** the
    understatement gets in any fleet a deployment would plausibly field. This is the
    one place in these findings where sweeping a parameter made a finding stronger
    rather than narrower, and the direction is the uncomfortable one: the i.i.d.
    assumption gets more dangerous as the fleet scales, which is the opposite of how a
    designer would expect a statistical assumption to behave.

??? warning "The first version of this measurement was noise, and here is why"
    P(wrong majority) was initially *estimated* from 40 drawn fleets. Its standard
    error near 0.1 is about 0.05, and the result duly showed clustered cells **below**
    independent ones at two rates, an ordering the mathematics forbids. The quantity has
    a closed form; sampling it invented noise and then reported the noise as a reversal.

    The rewrite computes it exactly and samples only the conditional agreements, which
    is cheaper as well as correct. The lesson generalises past this script: **before
    estimating anything, check whether it can be derived.** A simulated quantity and a
    computed one look identical in a results table.

!!! note "What this does not settle"
    Equal-sized schools, a single wrong standard, and correlation modelled as
    all-or-nothing per school. Real cohorts overlap, partially agree, and drift, and
    every one of those sits between the two extremes bracketed here rather than outside
    them. The conditional agreements rest on 60 draws per cell, which is thin for the
    conditionals though it does not touch the exact probabilities. What the pair of
    columns establishes is that the i.i.d. assumption is load-bearing and unstated, not
    where a particular organisation would land between them.
