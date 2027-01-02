---
description: When a wrong rule fails on exactly the hard cases, a hard case and a wrong reviewer leave the same pattern in the answers. Letting the estimator say that some cases are just hard did not help here.
---

# 17. Adding item difficulty does not separate a hard case from a wrong analyst

When a wrong rule fails on exactly the hard cases, a hard case and a wrong reviewer leave the same pattern in the answers. Letting the estimator say that some cases are just hard did not help here.

`scripts/measure_difficulty_confound.py`, `src/pharos/inference.py`, `results/difficulty_confound.json`

[Finding 12](12-majority-cliff.md)
showed agreement-based estimators failing once a wrong standard holds the majority, and
the natural objection is that the estimator was too simple. Dawid-Skene blames the
annotator for every disagreement. The obvious missing term is the **item**: some cases
sit near the boundary and everyone struggles with them. Whitehill et al. (NIPS 2009)
add exactly that, estimating labeler ability, item difficulty and the true label
jointly. That model is now implemented here as `pharos.inference.glad`.

This corpus can test it unusually well, because it carries a real difficulty structure
built for an unrelated reason. The significant class is a conjunction of three facts,
and three of the ten background patterns carry **two** of those three. Those routine
items sit one fact from the boundary:

Items whose signature overlap puts them one fact from the boundary are counted in the
generated table below, beside the difficulty each fleet estimates for them. Overlap 2 is
the near-boundary class: routine under the correct rule, and exactly the class a
two-of-three reviewer gets wrong.

The 52 near-boundary items are also **exactly** the items a reviewer holding a
two-of-three standard gets wrong. "This item is ambiguous" and "this reviewer applies
the wrong rule" predict identical data.

**The control decides it.** Estimated difficulty by true overlap, under fleets that
differ only in composition:

<!-- BEGIN GENERATED: difficulty-confound -->
| Fleet | ovl=0 | ovl=1 | **ovl=2** | ovl=3 | Spread | Converged |
| --- | --- | --- | --- | --- | --- | --- |
| correct fleet (control) | 1.085 | 1.085 | 1.085 | 1.085 | 1.000 | yes, 1 iter |
| correct, 15% random slip | 1.578 | **2.120** | 1.954 | 1.683 | 1.343 | yes, 10 iter |
| 3 of 9 wrong standard | 0.911 | 0.911 | **2.318** | 0.911 | 2.543 | yes, 6 iter |
| 5 of 9 wrong standard | 0.885 | 0.885 | **3.421** | 0.885 | 3.867 | yes, 25 iter |

| Signature facts present | ovl=0 | ovl=1 | **ovl=2** | ovl=3 |
| --- | --- | --- | --- | --- |
| Items | 40 | 39 | 52 | 69 |

Estimated item difficulty by true signature overlap, under fleets differing only in composition. **Bold** in each row marks that row's own peak, read from the artifact rather than asserted in prose.
<!-- END GENERATED: difficulty-confound -->

**A correct fleet finds no difficulty structure at all.** Spread 1.0, flat across the
corpus, because the correct rule resolves a two-of-three item unambiguously: two is not
three, so the item is routine and there is nothing to be uncertain about. Every bit of
the structure in the rows below it is manufactured by the reviewers.

So the estimator does not fail by being unable to find the wrong analysts. It fails by
**relabelling a wrong standard as a property of the data**, and the two diagnoses call
for opposite actions:

- *"These items are hard"* → clarify the guidance, accept lower accuracy on them, and
  leave the reviewers alone.
- *"A third of the fleet holds the wrong rule"* → retrain those reviewers, and expect
  full accuracy afterwards.

A governance process reading GLAD's output takes the first, which is the wrong one.

**And the ability estimate names the wrong people.** Difficulty is not the only parameter
GLAD reports. It also scores each reviewer, and that score is the one a supervisor would
actually query, because it answers *whom do I retrain*:

| Fleet | wrong-standard reviewers | correct reviewers | Verdict |
| --- | --- | --- | --- |
| 3 of 9 wrong standard | 1.62 | 4.00 | correct: the wrong rule scores 2.5x lower |
| 5 of 9 wrong standard | **3.89** | **2.00** | inverted: the wrong rule scores 1.95x *higher* |

Below the majority the estimate is right, and a supervisor acting on it retrains the
three reviewers who hold the wrong rule. Above it the ranking flips, and the same
supervisor acting on the same field retrains the four who are correct while certifying
the wrong standard as the expert one. The ability score tracks the majority rather than
the truth, which is finding 12's cliff again in the one parameter that was supposed to
survive it: item difficulty was added to explain away disagreement the fleet could not
resolve, and it relocates the error rather than isolating it.

This is why the failure is worse than a low agreement number. At 5 of 9, agreement of
0.660 at least announces that something is wrong. The ability column does not: it is
confident, well separated, and backwards. The inversion holds at every corpus size
swept below, which is more than can be said for the CC-Rasch row.

**Random error is not exempt, and has a different signature.** The 15%-slip row inflates
difficulty with no wrong standard anywhere, but the shape is different in the way that
matters: it is elevated across *every* band, 1.58 to 2.12, rather than concentrated on
one. The systematic rows do the opposite: three of the four bands sit at or below the
control value and a single band carries the whole effect.

That is the discriminating shape, and it is not "which band peaks". This section
previously said the slip row peaks at overlap 0, *furthest* from the boundary, and drew
the contrast from that. It peaks at overlap 1, and the claim was never measured: it was
written beside a run and never re-read against the artifact. The contrast survives the
correction because it never depended on which band happened to be highest: random
error raises the floor everywhere, systematic error raises one band and leaves the rest
flat. Any annotator error inflates apparent difficulty; only systematic error inflates it
*at the boundary* while leaving the others at the control value.

It is a shape rather than a magnitude: the slip row's spread of 1.343 is smaller than
3-of-9's 2.543, but a single summary number cannot tell you which band carries it, and
the peak alone cannot either.

??? warning "This section published different numbers, and the reason is worth recording"
    Every magnitude above changed on 2026-08-02. The first version of this measurement
    reported spreads of 18.9 and 34.1, an ability inversion of 31x, and a random-slip
    row that did not converge at all, with a whole subsection explaining that GLAD is
    "an unregularised maximum-likelihood fit whose parameters are unbounded" and that
    its magnitude therefore could not be quoted.

    That explanation was about our implementation, not about GLAD. Whitehill et al.
    specify priors in their section 3.1, and this had omitted them: *"In our
    implementation we used Gaussian priors (mu = 1, sigma = 1) for alpha. For beta, we
    need a prior that does not generate negative values. To do so we re-parameterized
    beta = e^beta' and imposed a Gaussian prior (mu = 1, sigma = 1) on beta'."* Without
    those terms the residual never reaches zero as the sigmoid saturates, the
    parameters climb without bound, and EM never settles. With them, every composition
    converges in under 40 iterations and the divergence disappears entirely.

    **The finding survives and the caveat does not.** The control is still exactly flat,
    the structure still appears only when reviewers hold a wrong standard, it is still
    localised on precisely the band a two-of-three reviewer errs on, and the ability
    estimate still inverts at the majority. What changed is that the effect is smaller
    than first reported (an inversion of 1.95x rather than 31x) and that nothing
    needs withdrawing for want of convergence, because everything now converges.

    The lesson is narrower than "check your implementation". It is that a *negative*
    result about someone else's method is the one to re-derive from their paper before
    publishing, because a missing regulariser looks exactly like the method failing,
    and the failure is more interesting than the bug so it gets less scrutiny. Zheng et
    al.'s report that GLAD converges slowly made the wrong answer more plausible, not
    less.

!!! note "Independent corroboration, from a benchmark that was not looking for this"
    Zheng et al. report that "the methods that model task difficulty (GLAD) or
    latent topics (Multi) in tasks do not perform significantly better in quality;
    moreover, they often take more time to converge": measured across real datasets,
    against many alternatives, with no wrong-standard construction anywhere in sight.
    That is the *what*. This finding supplies a *why* for at least one common case: where
    the hard items and the reviewer's blind spot coincide, the difficulty term has an
    error to absorb, and absorbing it is not the same as modelling it.

    Zheng, Li, Li, Shan and Cheng, *Truth Inference in Crowdsourcing: Is the Problem
    Solved?*, PVLDB 10(5):541-552, 2017.

**The strongest objection is that GLAD is too coarse, and it does not hold.** A
two-of-three reviewer is not globally unreliable. They are exactly right on the
significant class and wrong only on routine items at the boundary, and GLAD gives each
reviewer a single ability number that cannot express that. This is not our observation:
Singer et al. make it about GLAD directly, that a single ability per annotator
"prevents them from distinguishing majority-class competence from minority-class
competence", and their **CC-Rasch** model conditions both ability and difficulty on the
class to fix it. It is five days old at time of writing and is the best available
answer to the objection, so it is implemented in `pharos.inference.cc_rasch` and run on
the same fleets:

| Fleet | Dawid-Skene | GLAD | CC-Rasch | Routine-class gap |
| --- | --- | --- | --- | --- |
| correct (control) | 1.000 | 1.000 | 1.000 | - |
| correct, 15% random slip | 0.990 | 0.990 | 0.979 | - |
| 3 of 9 wrong standard | 1.000 | 1.000 | 1.000 | **+4.12** |
| **5 of 9 wrong standard** | **0.660** | **0.660** | **1.000** | **+3.92** |

Read on its own, that bottom row says class-conditioning *answers* the objection:
CC-Rasch recovers the truth exactly where Dawid-Skene and GLAD both collapse to 0.660.
**It does not, and the reason it does not is the more useful result.**

!!! danger "CC-Rasch is bimodal here, and the committed corpus size sits on one mode"
    The corpus size is a nuisance parameter: it should move the estimate a little and
    move no conclusion at all. Sweeping it moves this conclusion all the way.

    | `--events` | Dawid-Skene | CC-Rasch | Routine-class gap |
    | --- | --- | --- | --- |
    | **200** (committed) | 0.660 | **1.000** | +3.92 |
    | 300 | 0.669 | 0.669 | - |
    | 400 | 0.656 | 0.656 | +0.002 |
    | 500 | 0.637 | 0.637 | - |
    | 600 | 0.635 | 0.635 | +0.027 |
    | 700 | 0.633 | 0.633 | did not converge |
    | 800 | 0.637 | **1.000** | +4.32 |
    | 900 | 0.626 | **1.000** | +3.97 |

    CC-Rasch does not degrade smoothly between these. It lands on one of two answers:
    the truth exactly, or the wrong-standard majority exactly, with nothing in between.
    That is the signature of label switching: two mirror-image solutions fitting the
    data equally well, with the draw deciding which one EM reaches. The identifiability
    machinery in `pharos.inference` was added to prevent precisely this and is evidently
    not sufficient to.

    **So no CC-Rasch number here is quotable in either direction.** Not the 1.000, which
    would say the objection is answered, and not the 0.660s, which would say it fails
    identically. Five of eight sizes support the second reading and three the first,
    which is a statement about the estimator's identifiability rather than about
    class-conditional modelling. Fixing it is open work.

!!! danger "Fleet size decides which estimators agree, and 9 is the size where they all look alike"
    Fleet size is the other researcher degree of freedom here, and nothing chose 9 on
    principle. Sweeping it, at a bare majority holding the wrong standard:

    | Fleet | Dawid-Skene | GLAD | CC-Rasch | GLAD ability inverted |
    | --- | --- | --- | --- | --- |
    | 5 | 0.660 | 0.660 | 0.660 | yes |
    | **9** (committed) | **0.660** | **0.660** | 1.000 | yes |
    | 15 | **1.000** | 0.660 | 1.000 | yes |
    | 25 | **1.000** | 0.660 | 1.000 | yes |
    | 51 | **1.000** | 0.660 | 1.000 | yes |

    **Dawid-Skene recovers the truth at a bare majority once the fleet reaches 15**, and
    CC-Rasch already does at 9. **GLAD never does, at any size.** The three estimators
    only *all* fail together at a fleet of five, which is the reading the original claim
    rested on; by nine, two of three; from fifteen, only GLAD. The artifact records that
    as an invariant (`fleets_where_all_three_estimators_agree`) rather than leaving it
    to be read off the table, because an earlier draft of this paragraph said all three
    sat at 0.660 at nine while the table beside it showed CC-Rasch at 1.000.

    Two things this does *not* undo. GLAD's failure is size-independent, and its ability
    inversion holds at **every** size tested, so the claim this finding is actually
    about, that adding an item-difficulty term converts a wrong standard into a property
    of the data, is the part that survives the multiverse. What it does undo is the
    sentence that all three agree to three decimals: true at 9, false from 15.

    The reason nobody had checked is that `FLEET = 9` was a module constant in this
    script and in `measure_correlated_fleets.py`, so the parameter that decides the
    result could not be varied without editing source. Both now take `--fleet`, and the
    default reproduces every committed number exactly.

    Reported as a multiverse rather than a single specification, after Linde et al.
    ([arXiv:2605.19745](https://arxiv.org/abs/2605.19745), 2026), whose point is that
    sweeping the defensible choices mostly exposes *computational failures that
    otherwise go unreported*, which is what happened twice in this finding.

What survives the sweep is the part that does not depend on CC-Rasch. Dawid-Skene and
GLAD agree with each other and drop to roughly 0.63-0.67 at the crossing at *every*
size, and GLAD's per-reviewer ability inverts at every size. The confound is established
against those two estimators. Whether a correctly identified class-conditional model
escapes it is now an open question, and this repository cannot currently answer it.

!!! note "What this does not settle"
    Two estimators of this family, one wrong standard, one corpus whose difficulty
    structure is discrete and known. The finding is not that item-difficulty modelling
    is worthless; it is that in a setting where the hard items and the reviewer's blind
    spot coincide by construction, it converts one into the other, and that coincidence
    is the normal case rather than a contrived one whenever a rule has a boundary.

    Both estimators are implemented here from their papers rather than adapted from
    reference code, and both needed a correction found by checking that EM's
    observed-data log-likelihood rises monotonically. GLAD was missing its priors.
    CC-Rasch's centring step shifted ability and difficulty in *opposite* directions,
    which is not the gauge transformation the constraint calls for: the model depends
    on their difference, so both must move the same way. Before that fix its likelihood
    fell between iterations and it stalled on one composition. The monotonicity check
    is cheap, it is the definitive test that an EM implementation is doing EM, and it
    caught what reading the code twice did not.
