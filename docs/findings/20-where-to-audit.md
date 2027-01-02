---
description: If an expert can check only some cases, the ones the fleet disagrees on were the best choice in most of our tests. That holds while the wrong rule is about how much evidence is enough, and it fails in the next finding.
---

# 20. Audit where the fleet splits, and the prediction that said otherwise

If an expert can check only some cases, the ones the fleet disagrees on were the best choice in most of our tests. That holds while the wrong rule is about how much evidence is enough, and it fails in the next finding.

`scripts/measure_audit_policy.py`, `results/audit_policy.json`

[Finding 19](19-authority-price.md) drew
its anchors uniformly and said so as a limitation: an authority auditing the *hardest*
items would be assuming the question, because knowing which items are hard is knowing
where the fleet is wrong. Uniform is an honest floor and a poor proposal. This prices
what a selection policy buys on top of it.

**A policy may read only what the aggregator can see** under
[finding 18](18-secure-aggregation.md)'s
protocol: per-task vote sums, per-task contributor counts, and the estimator's own
posterior. It may not read a per-analyst stream, because there is none, and it may not
read ground truth, because then it is an oracle. The oracle is measured anyway, apart
from the rest, so that a policy scoring near it is known to be near the ceiling rather
than merely better than the floor.

<!-- BEGIN GENERATED: audit-policy -->
| Wrong of 9 | `uniform` | `margin` | `posterior` | `consensus` | `oracle` † |
| --- | --- | --- | --- | --- | --- |
| 5 | 8 (2–20) | **2** | 2 | 80 | 2 |
| 6 | 45 (30–60) | **20** | 20 | 80 | 20 |
| 7 | 80 (60–80) | **30** | 30 | 95 | 30 |

Items an authority must rule on to repair the estimate, out of **97 auditable** tasks (200 in the corpus). Lower is better; bold is the winning deployable policy. † `oracle` reads ground truth and is a bound rather than a method.

`uniform` is a draw, not a rule: its cell is the median over 21 draws with the full range in brackets. The other policies select from the aggregate and have no draw to vary.
<!-- END GENERATED: audit-policy -->

**Uncertainty sampling wins, and it ties the oracle exactly.** Auditing the tasks the
fleet splits on repairs six-of-nine at **20** items against uniform's median 45, and
seven-of-nine at **30** against 80. Scoring against the estimator's posterior instead
of the raw votes gives the identical answer at every cell.

!!! note "How much of that margin is the policy, and how much is the draw"
    `margin` is deterministic given the aggregate; `uniform` is a sample, so the
    comparison is only as good as the baseline's spread. Over 21 draws it is wide, and
    the margin does not survive everywhere:

    - At **five** wrong, uniform's *best* draw needs **2** items, exactly what
      `margin` needs. The bare-majority advantage is a median effect, not a guarantee,
      and a single lucky audit would have shown no advantage at all.
    - At **six** and **seven** wrong it holds against every draw: uniform's best is 30
      and 60 against `margin`'s 20 and 30, so no draw of the baseline reaches the
      targeted policy.

    The claim that survives is therefore the one about the compositions where the price
    had exploded, which is also where it matters. Reporting the baseline as a point
    estimate would have made all three look alike.

!!! danger "The prediction this script was written to test was wrong"
    It predicted that uncertainty sampling would **lose**, and lose to the policy that
    inverts it. The reasoning: the failure this whole line of work is about is a wrong
    standard held *confidently* by a majority, so the corrupted items ought to be the
    ones the fleet agrees on, and a budget spent where the fleet disagrees ought to be
    spent where the fleet is already right.

    That conflated two different things. A wrong majority means the votes on a
    corrupted item break the wrong way; it does not mean the item is unanimous. The
    mistaken reviewers here differ from the correct ones by one escalation threshold,
    so they diverge only on **boundary** items, and a boundary item is exactly an
    item the fleet splits on. Disagreement is not orthogonal to the failure. It is the
    failure's signature.

    **`consensus` is much worse: it needs 80 items where `margin` needs 20.**

    !!! danger "Retracted 2026-08-05: it is not *harmful*, only useless"
        This paragraph used to claim that a badly chosen audit "corrupts the estimate
        it was meant to repair", and read the fall from 0.660 to 0.108 as evidence of
        it. An independent review checked label by label: `consensus` changes **zero**
        unanchored labels at budgets 2 through 60, and at 80 and 95 every change it
        makes is a *correction*. The fall is exactly $(64-b)/(97-b)$: pure
        denominator, the same scoring artifact retracted in finding 21.

        The stated mechanism (that anchoring agreed items makes the estimator trust the
        wrong majority harder) did not happen; the estimate is untouched. A badly
        chosen audit wastes the budget and does nothing else, which is a duller claim
        and the one the data supports.

!!! warning "Why it ties the oracle, and what that costs the claim"
    `margin`'s selection is a **subset of the items the fleet gets wrong** at every
    budget that fits inside that set: the estimator gets **33** of the auditable 97
    wrong at zero anchors, and up to a budget of 33 every item `margin` picks is one of
    them, 20 of 20 at a budget of 20, 30 of 30 at 30. Above 33 neither `margin` nor
    the oracle can keep the property, because there are only 33 wrong items to pick;
    both saturate there. That is why it matches the oracle exactly rather than
    approaching it, and it is a property of a corpus whose difficulty structure is
    discrete and known, where the hard items and the reviewer's blind spot coincide by
    construction.
    [Finding 17](17-hard-or-wrong.md)
    already names that coincidence and reports what it costs a different estimator.

    So the claim that travels is conditional: **when a wrong standard manifests as
    boundary disagreement, audit where the fleet splits.** The claim that does *not*
    travel is that disagreement sampling is optimal in general. Where a wrong standard
    is genuinely unanimous, the signal this policy reads does not exist, and nothing
    here says what to do instead.

## Half of finding 19's budget was unspendable

On this corpus, only **97 of 200** tasks are ever observed by the aggregator at these
compositions. The pool differs by corpus, from 83 to 99 over the eight in
[finding 26](26-eight-corpora.md). The
rest were passed up by every reviewer, so no contributor's confusion matrix touches them
and an anchor placed there constrains nothing. Finding 19 drew uniformly from all 200,
which means roughly half its budget went to tasks that could not repay it.

Restricting the same uniform draw to the auditable pool is by itself a large
improvement (six-of-nine falls from 100 items to 45) before any policy is applied.
Read finding 19's "50% of the round" as 50% of the corpus and **47.4%** of what was
actually auditable: about half either way.

## A fallible authority

Finding 19 gave the authority perfect ground truth. Chew and Williams
([arXiv:2607.15455](https://arxiv.org/abs/2607.15455), July 2026) build their method on
the opposite assumption, that audit labels are themselves noisy and that auditor
disagreement reflects genuine ambiguity rather than only random error; they sample the
audit set by probability rather than selecting it. Sweeping the authority's own error
rate under the winning policy:

<!-- BEGIN GENERATED: fallible-authority -->
| Wrong of 9 | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- |
| 5 | 2 | 2 | 2 | 2 |
| 6 | 20 | 20 | 20 | 30 |
| 7 | 30 | 30 | 30 | not repaired |
<!-- END GENERATED: fallible-authority -->

**Up to one error in ten, an imperfect authority costs nothing extra.** An auditor wrong
one time in ten buys the same repair as a perfect one at every composition. At one error
in five the price rises with six of nine wrong, and with seven of nine wrong no budget
repairs the fleet. What the anchors contribute is information the fleet does not already
contain, so a few wrong ones leave enough right ones to pull against a majority that was
uniformly wrong. The more of the fleet is wrong, the less of that error it can carry.

??? warning "Corrected 2027-01-02: the last cell of this table"
    It was typed by hand and said 30 items for seven wrong at one error in five. The
    result file says that fleet was never repaired
    ([#141](https://github.com/ajbarea/pharos/issues/141)). The table is generated from
    the file now.
