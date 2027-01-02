---
description: Past the tipping point the wrong answer fits the votes at least as well as the right one. A better starting guess did not rescue the estimate there in any of our tests. Right at the tipping point it sometimes did.
---

# 25. The cliff is not where we pointed the estimator, except at the crossing itself

Past the tipping point the wrong answer fits the votes at least as well as the right one. A better starting guess did not rescue the estimate there in any of our tests. Right at the tipping point it sometimes did.

Every finding from 12 onward rests on Dawid-Skene reporting the wrong standard as the
truth once enough of the fleet holds it. And `inference.py` has said in its own docstring,
since the day it was written, that EM started from the majority vote "is drawn toward
whatever the majority believes."

That is a researcher degree of freedom sitting directly underneath the headline result,
and it is the first thing a reviewer reaches for. The Dawid-Skene log-likelihood is
non-convex; majority-vote initialisation carries no global-optimality guarantee. Zhang,
Chen, Zhou and Jordan ([JMLR 17, 2016](https://jmlr.org/papers/volume17/14-511/14-511.pdf))
initialise from a spectral method of moments and prove optimal convergence for the
two-stage estimator precisely because the conventional start does not have that property;
the plainer remedy named in the same literature is many random restarts scored by
likelihood. Neither had ever been tried here.

So the question is sharp, and it has opposite answers: **is the wrong answer the
maximum-likelihood fit, or merely the basin the conventional start falls into?** A local
optimum is escapable, and findings 12 and 17 through 24 would shrink to statements about
one initialiser. A global optimum is not escapable by any initialiser at all.

<!-- BEGIN GENERATED: estimator-initialization -->
| Fleet | Wrong | Draws broken | Draws with an escape | Restarts recovering | Median log-likelihood gap |
| --- | --- | --- | --- | --- | --- |
| 9 | 5 *(crossing)* | 8/8 | 2 | 0.109 | -18.7 |
| 9 | 6 | 8/8 | 0 | 0.008 | -109.5 |
| 9 | 7 | 8/8 | 0 | 0.000 | +0.0 |
| 9 | 8 | 8/8 | 0 | 0.000 | -0.0 |
| 9 | 9 | 8/8 | 0 | 0.000 | +0.0 |
| 15 | 8 *(crossing)* | 6/8 | 1 | 0.193 | -32.0 |
| 15 | 9 | 8/8 | 0 | 0.082 | -85.9 |
| 15 | 10 | 8/8 | 0 | 0.027 | -177.3 |
| 15 | 11 | 8/8 | 0 | 0.004 | -268.2 |
| 15 | 12 | 8/8 | 0 | 0.000 | +0.0 |
| 15 | 13 | 8/8 | 0 | 0.000 | +0.0 |
| 15 | 14 | 8/8 | 0 | 0.000 | +0.0 |
| 15 | 15 | 8/8 | 0 | 0.000 | +0.0 |

Every composition the published start gets wrong, over 8 corpus draws and 32 random restarts each, plus an uninformative start, an adversarial one, and the ground truth. An *escape* is a start that both fits strictly better and recovers the truth.

The gap is signed and the sign is the finding: it is the truth's log-likelihood minus the published answer's, so **negative means the wrong answer is the better fit**. It is negative everywhere past the crossing and grows with the share, which is why no likelihood-guided initialisation helps there. Exactly zero means the truth is not a fixed point at all: seeded there, EM leaves.
<!-- END GENERATED: estimator-initialization -->

**The escape exists, and it is confined to the crossing composition.** At the cell where
the cliff begins, a better start sometimes recovers the truth: 2 draws in 8 at nine
analysts, 1 in 6 at fifteen. Roughly a tenth to a fifth of random restarts find it when
it is there. So at exactly one composition per fleet, the published number reports a
local optimum rather than the estimator's preference, and that cell now carries the
caveat.

**Past the crossing, no start escapes, and the artifact says why.** The gap between the
truth's likelihood and the published answer's runs to tens and then hundreds of nats
against the truth. At six of nine it is about 110 nats; at eleven of fifteen, 268. The
truth is still *reachable* there (seeded at it, EM stays) but it is the strictly worse
fit, so **selecting by likelihood rejects it**. That is the sharpest form of the result:
a better initialiser cannot rescue a search whose objective prefers the wrong answer.

!!! note "Why the oracle start is a diagnostic and not a method"
    One of the starts swept is the ground truth itself. An estimator that needs the
    answer to find the answer is useless, and it is not proposed as anything else. It is
    the only way to separate "EM prefers the wrong answer" from "EM was aimed at it",
    because it is the one start guaranteed to be inside the truth's basin if a basin
    exists. Where EM seeded at the truth walks away from it (seven of nine and above)
    the truth is not a fixed point of the likelihood at all, and the question of finding
    it with a better initialiser does not arise.

**Random restarts are the wrong fix even where an escape exists.** Reported as a rate
rather than a boolean, because one restart in thirty-two and thirty in thirty-two are the
same yes and different methods. Where the escape exists, restarts find it around 11-19% of
the time; where it does not, they land on the inverted labelling instead: agreement near
0.35, which is label switching, the failure the identifiability machinery in the
class-conditional model was added to prevent and
[finding 17's note](17-hard-or-wrong.md)
already records there.

!!! warning "What this does and does not license"
    It licenses keeping findings 12 and 17 through 24 as stated, with one added scope
    condition: **at the crossing composition itself, the reported failure is
    initialisation-dependent on some corpora.** Everywhere past it the failure is a
    property of the likelihood.

    It does not license the claim that no initialiser anywhere could do better. Thirty-two
    restarts bound how large an unfound basin could be (a basin covering a tenth of the
    space is missed with probability 0.034) rather than proving none exists. A spectral
    initialisation of the kind Zhang et al. prove optimal is not implemented here, and is
    the obvious next thing to build.

This is the objection that would have been asked first and answered worst. It cost one
argument on an existing function and one script; it should have been run before finding
12 was published, not thirteen findings later.
