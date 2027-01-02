---
description: Adding noise to the answers does not stop this attack, because the attack never reads the answers. Noise on who took part does weaken it, but only at levels that spoil most of the labels.
---

# 15. The standard privacy mechanism spends the budget on the wrong variable

Adding noise to the answers does not stop this attack, because the attack never reads the answers. Noise on who took part does weaken it, but only at levels that spoil most of the labels.

`scripts/measure_privacy_budget.py`, `src/pharos/budget.py`, `results/privacy_budget.json`

Finding 11's control ladder was k-anonymity, rarity suppression, subsampling, and
pooling. Every one of those we invented. **Differential privacy, the field's default
control and the mechanism this work's motivating abstract promises, was absent**,
and stayed absent across three findings, because a self-generated list carries no signal
that it is incomplete.

Closing the omission turned out to matter more than adding a row.

**Value noise cannot help, at any epsilon.** The attack reads the map from pseudonym to
task-identifier set. It never inspects a verdict, a released label, or a word of text.
Any mechanism acting on contribution *values* is therefore the identity function as far
as the attack is concerned, which is a proposition rather than a measurement. Measured
anyway, because a claim that a standard defence is useless should be demonstrated:

| Verdict flip rate | 0.0 | 0.1 | 0.25 | **0.5** |
| --- | --- | --- | --- | --- |
| Recovery | 0.205 | 0.205 | 0.205 | **0.205** |

At a flip rate of 0.5 the verdict carries no information whatsoever and recovery has
not moved. This is the shape of the mistake the finding exists to prevent: noise added
to what a system *reports* while the leak is in what it *touches*.

**Participation noise works, and the composed budget is what it costs.** The variable
that leaks is whether a contribution about task T exists under pseudonym P at all, so
the mechanism is randomized response over that indicator: keep an eligible contribution
with probability `keep`, and fabricate one on an unreachable task with probability
`fabricate`. The second half is what buys deniability and is exactly what subsampling
lacks.

<!-- BEGIN GENERATED: privacy-budget -->
| Keep | Fabricate | Recovered | Label noise | epsilon per indicator | epsilon composed |
| --- | --- | --- | --- | --- | --- |
| 0.9 | 0.1 | 0.210 | 0.3603 | 2.20 | 435.1 |
| 0.8 | 0.2 | 0.155 | 0.5602 | 1.39 | 274.5 |
| 0.7 | 0.3 | 0.095 | 0.6823 | 0.85 | 167.8 |
| 0.6 | 0.4 | 0.070 | 0.7716 | 0.41 | 67.5 |

Participation noise against a baseline recovery of 0.205 over 200 analysts. `epsilon composed` is the better of basic and advanced composition across 198 indicators at delta = 1e-05. Read the label-noise column beside it: the setting that suppresses the attack corrupts most of the labels, and an epsilon in the hundreds is a budget in name rather than a guarantee.
<!-- END GENERATED: privacy-budget -->

Recovery here is again what *this* attack achieves, so the column bounds leakage from
below; the epsilon columns, by contrast, bound it from above for any adversary, which
is exactly why a mechanism with a stated budget is worth more than a control validated
against one attack. That contrast is the reason this finding is worth having even
though its numbers are worse than the ladder's.

**The two epsilon columns are the finding.** Randomized response bounds the likelihood
ratio for *one* indicator, and the attack observes all of them: two clearances in this
fleet are separated by as many as **198 tasks**, so the guarantee against an adversary
telling one from the other is the budget composed over that set. At the strongest
setting tested, a per-indicator ε of **0.41** looks excellent and the composed ε is
**67.5**, which is not a privacy guarantee in any usual sense. It costs **77.2% label
noise** to get there.

Quoting the per-indicator figure alone would describe a mechanism far stronger than the
one deployed. That is not a hypothetical failure; it is the number a deployment would
naturally report.

Two smaller results in the table. **Subsampling has infinite epsilon**, which is why it
sat in finding 11's ladder as a cost with no protection beside it: dropping
contributions makes a stream sparser without making any surviving contribution
deniable. And recovery at `keep=0.9, fabricate=0.1` is *higher* than the baseline,
0.210 against 0.205, which at 200 analysts is one person and is read as noise rather
than as noise-helping-the-attack.

!!! note "What this does not settle"
    One mechanism family, one fleet, and epsilon computed for an adversary
    distinguishing two clearances rather than for the full recovery task the attack
    actually performs, which would need a different accounting. The composed bound uses
    the widest separation in the fleet, so it is the worst case rather than the typical
    one. A mechanism designed for set-valued participation, rather than randomized
    response applied per indicator, might compose far better and is not tested here.
    Nothing about the arithmetic says DP is the wrong tool; it says this application of
    it does not deliver a usable guarantee at any utility worth having.
