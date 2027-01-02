---
description: How big a difference each test size can show, and which claims rest on too few cases to settle.
---

# What these sizes can resolve

How big a difference each test size can show, and which claims rest on too few cases to settle.

`scripts/measure_power.py`, `results/power.json`

Model-dependent findings here run anywhere from 24 to 600 tasks, and that spread is
the point rather than an inconsistency: the effects claimed differ by an order of
magnitude, so the size each one needs does too. This prices every claim instead of
arguing about a single convention, and the two claims it flagged as underpowered have
since been rerun at the size it named. The interval machinery is the same one the
measurements use, and the class balance is read from the corpus rather than assumed.

| Evaluation size | 95% half-width | Smallest resolvable difference |
| --- | --- | --- |
| 24 | 0.188 | 0.375 |
| 30 | 0.183 | 0.367 |
| 40 | 0.150 | 0.300 |
| 60 | 0.125 | 0.250 |
| 120 | 0.083 | 0.167 |
| 240 | 0.063 | 0.125 |
| 600 | 0.038 | 0.075 |
| 2000 | 0.021 | 0.042 |

The second column is the number that matters: two conditions separate only when the
gap between them exceeds roughly one half-width on each side, which is stricter than
the test in `uncertainty.resolves_difference`.

**Every headline claim against the size it was actually run at:**

A claim measured against a *fixed* reference is cheaper to resolve than one comparing
two measured conditions, and the table prices them differently. The majority floor,
the stated-rule ceiling, and an adversary's guessing prior are all computed exactly
from a generated corpus, so they carry no sampling noise of their own and the gap has
to clear one half-width rather than two. Charging them double was an error in an
earlier version of this section, and it understated two claims.

The four finding 5 rows count each of the 600 tasks four times, once per shot count, so
their n is 600 rather than 2400. At 600 the 2-shot gap of 0.049 is unresolved, because
the table's rule asks for 0.075; the other three verdicts stand
([#124](https://github.com/ajbarea/pharos/issues/124)).

<!-- BEGIN GENERATED: power-claims -->
| Finding | n | Gap it rests on | vs | Verdict | Claim |
| --- | --- | --- | --- | --- | --- |
| 3b | 40 | 0.125 | constant | unresolved (needs n≥120) | qwen2.5-3b (0.775) clears the majority floor (0.650) |
| 3b | 40 | 0.154 | constant | **resolved** | mistral-7b (0.487) is below the majority floor (0.641) |
| 5 | 2400 | 0.003 | condition | unresolved (needs n>2000) | 8 shots (0.485) beats 0 shots (0.481) -- REFUTED at n=2400 |
| 5 | 2400 | 0.049 | condition | **resolved** | 2 shots (0.433) is worse than 0 shots (0.481) -- direction only |
| 5 | 2400 | 0.515 | constant | **resolved** | 8 shots (0.485) is below the stated-rule ceiling (1.000) |
| 5 | 2400 | 0.200 | constant | **resolved** | 8 shots (0.485) is below the majority floor (0.685) |
| 6 | 60 | 0.463 | condition | **resolved** | adapter (1.000) beats the base model (0.537) |
| 10 | 600 | 0.533 | condition | **resolved** | any-one adapter matches teacher (1.000) not world (0.467) |
| 10 | 600 | 0.059 | condition | unresolved (needs n≥1000) | inattentive adapter (0.923) beats its own teacher (0.864) |
| 11 | 200 | 0.100 | constant | **resolved** | linkage recovery (0.205) beats the guessing prior (0.105) |
| 11 | 50 | 0.820 | condition | **resolved** | RESTRICTED analysts (0.820) are recovered where OPEN (0.000) are not |

**8 of 11** resolve at the size they were run.
<!-- END GENERATED: power-claims -->

The pattern is the useful part. **The claims this
project makes strongly rest on large gaps and are comfortably resolved**; the ones
that are not are mostly ones it already declines to make. Two deserve naming:

??? warning "Corrected 2026-08-01"
    This table previously charged every claim two half-widths, including those
    measured against an exactly-known reference, and reported "mistral-7b is below
    the majority floor" as unresolved at n=40. That contradicted
    [finding 3b's own interval table](03b-over-escalation.md),
    where mistral's `[0.275, 0.600]` excludes the 0.625 floor outright. The
    inconsistency was in this section, not in finding 3b, and the corrected
    accounting reconciles the two. No measurement was rerun and no score changed.

??? warning "Corrected 2026-08-05: this table was reading a hand-typed copy of itself"
    Every claim above used to be written out by hand (the effect size and the
    quoted scores together) in a table inside `scripts/measure_power.py`. It was
    prose wearing a data structure's clothes, and it fed a *generated* block, so the
    page rendered it faithfully and it went stale silently when the corpus was
    re-measured on 2026-08-04.

    The visible symptom was the bullet that used to sit here, reporting
    `qwen2.5-3b (0.625) clears the majority floor (0.625)` and reasoning at length
    about a dead heat that no sample size could resolve. The 0.625 belonged to
    **qwen2.5-14b**, a different model in the same table. The artifact says
    qwen2.5-3b scores **0.775** against a floor of **0.650**, not a tie, a gap of
    0.125, unresolved at n=40 and resolvable at n=120. Everything the old bullet
    concluded about ties being permanently unresolvable was sound reasoning applied
    to two numbers that were never measured together.

    The claims are now read from the artifacts, so only the *shape* of each claim is
    written down. The table marks three of the eleven unresolved at the size they were
    run and says what each would need. Finding 5's 2-shot row makes four, counted at 600.

- **"8 shots beats 0 shots" was bought, and the claim died.** This table used to say
  it needed n≈600, an order of magnitude more than the 30 it was measured at. We ran
  it. The lift is not there:
  [finding 5](05-in-context-learning.md) reports 8 shots at
  0.485 against a zero-shot 0.481, a gap of 0.003 that would need more than 2000
  tasks to separate, and the row above records the refutation rather than deleting
  it. The companion claim, that 2 shots is *worse* than 0, is the closest thing to a
  resolved difference here and still is not one.

That bullet is why this section is not a limitation. A static benchmark with 30
items is stuck with 30; a generator is limited only by compute, and 600 tasks is
roughly two hours of local inference. The table is therefore a purchase order rather
than a disclaimer, and the two purchases it has prompted so far both ended in a
retraction. That is the instrument working: an unresolved claim is not a quiet claim,
it is a claim with a price tag on it.
