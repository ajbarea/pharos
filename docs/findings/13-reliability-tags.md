---
description: A tag for how reliable a contributor is could stand in for a name. If reliability goes along with clearance, the tag can give the clearance away, and the leak measure from finding 11 does not show it.
---

# 13. A reliability tag can replace identity, and the leak metric cannot tell you when

A tag for how reliable a contributor is could stand in for a name. If reliability goes along with clearance, the tag can give the clearance away, and the leak measure from finding 11 does not show it.

`scripts/measure_tagged_aggregation.py`, `results/tagged_aggregation.json`

Three findings box each other in. A learner acquires its teacher's standard exactly,
so reliability weighting needs contributor identity
([finding 10](10-inherited-standards.md)). Identity is
what makes contributions attributable to a person, and pooling is the only free
control ([finding 11](11-stream-leak.md)).
Consensus cannot recover reliability from pooled outputs
([finding 12](12-majority-cliff.md)).
Identity is also what an audit trail needs, and auditability is not optional here: the
application this testbed serves is specified in terms of **auditable** training
signals, and provenance documentation for high-risk systems became an EU AI Act
obligation in August 2026.

The move left is a tag coarser than a person. Label each contribution with the
contributor's *reliability tier* rather than their identity: the aggregator can weight,
and nobody is named.

| Tagging scheme | Identifies an individual | Infers clearance | Groups |
| --- | --- | --- | --- |
| per-person (finding 11 baseline) | 0.205 | 1.000 | 200 |
| pooled, no tag | 0.000 | 0.330 | 1 |
| **tier, independent of clearance** | **0.000** | **0.330** | 3 |
| **tier, correlated with clearance** | **0.000** | **0.820** | 3 |

Naming the fleet's most common clearance level scores 0.330, so that is the floor a
tag has to beat to be leaking anything.

**The two tier rows are indistinguishable on the metric finding 11 uses and opposite
on the one that matters.** Both name nobody. The independent tag infers clearance at
0.330, exactly the prior, and discloses nothing. The correlated tag infers it at
**0.820**, because its three groups turn out to be *tier0 = 100% OPEN*, *tier1 = 100%
INTERNAL*, and *tier2 = the two highest levels*. It is a clearance label wearing a
reliability name, and every contribution carries it.

**This is the lower-bound problem made concrete.** Finding 11's recovery figures bound
leakage from below, and here is a scheme where the bound is vacuous: 0.000 from that
attack alongside 0.820 clearance inference from a different question asked of the same
stream. Any control validated only against one attack inherits this.

**It is also a limitation of finding 11's instrument, and worth stating plainly.**
That measurement scores an analyst as recovered only when the inference is unique
*and* attributable to them, which is the right question for "was someone named" and
the wrong one for "was a group characterised." Any tag coarser than a person scores
0.000 there by construction. Reading that zero as a privacy property would have let
this repository's own instrument certify a scheme that discloses clearance on every
record.

**What this means for the design.** The tag threads all three needles, but only under
an assumption the mechanism does not enforce and cannot check for itself: that
reliability tier is independent of clearance. On a real watch floor that assumption is
doubtful, since seniority plausibly drives both how much someone is read into and how
reliable their judgement is. So the deployable version of this is not "tag by tier",
it is "tag by tier **and measure the association between tier and clearance before
shipping**, and treat a non-trivial association as a disclosure." The measurement is
cheap; the assumption is the expensive part.

!!! note "What this does not settle"
    Three tiers, one fleet, one correlation structure, and clearance *level* rather
    than compartment set as the attribute inferred. The correlated case here is close
    to worst-case by construction, since tier is defined directly from level; a real
    association would be weaker and the leak proportionally smaller, though not zero.
    The independent case is best-case for the same reason. What the pair establishes
    is that the two ends differ enormously while looking identical to a per-analyst
    metric, not where a particular deployment would land between them.
