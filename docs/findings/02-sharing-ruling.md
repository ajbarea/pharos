---
description: Whether a fleet can share its verdicts hangs on one policy choice. If a yes-or-no answer may drop the need-to-know groups of the reports behind it, every verdict can be shared. If not, many cannot.
---

# 2. The design is bimodal on one policy ruling

Whether a fleet can share its verdicts hangs on one policy choice. If a yes-or-no answer may drop the need-to-know groups of the reports behind it, every verdict can be shared. If not, many cannot.

`scripts/measure_federation_eligibility.py`

Three aggregator ceilings, four capacities, 40 turns. Turns average **just under two
compartments of 4**, and most already sit high on the level ladder, because a
summary over eight sources joins nearly everything.

<!-- BEGIN GENERATED: sharing-by-capacity -->
| What a short answer does with its need-to-know groups | `FREETEXT` | `SPAN` | `SCALAR` | `ENUM` |
| --- | --- | --- | --- | --- |
| keep them (the default) | 0% to 52.5% | 0% to 52.5% | 0% to 52.5% | 0% to 52.5% |
| drop them | 0% to 52.5% | 0% to 52.5% | **100%** | **100%** |

Share of 40 summaries a shared adapter could learn from. Each range runs over 3 ceilings for the shared adapter. A summary rests on sources from 1.88 groups on average.
<!-- END GENERATED: sharing-by-capacity -->

!!! warning "The shape is the finding; the cell values are not bit-reproducible"
    This has now been measured four times. The mean compartments went 2.88 at n=8 on
    the pre-coverage-fix corpus, then 2.15, then 1.98, then **1.875**; the
    keep-compartments row went 0-12%, then 0-38%, then 0-50%, then **0-52%**. The
    **shape is identical in all four**: the bimodality sits on the compartment-shedding
    ruling and nowhere else.

    The last two differ by decode variation alone, not by code or corpus. This
    measurement calls a model (`label_by_provenance` classifies each turn's content)
     so it is subject to exactly what
    [finding 9](09-repeated-prompts.md)
    describes, and two runs at the same `--tasks 40` on the same commit landed 0.1
    compartments and two percentage points apart. Quote the mechanism and the
    bimodality. Do not quote a cell to three figures, and do not read a two-point
    move between runs as a change in anything.

So "may a low-capacity verdict shed the compartments of its sources?" is not a
detail. Answer no and the fleet is a set of unconnected local learners. Answer yes
and verdict-shaped outputs federate completely while prose never does, which
reproduces the design's split table from measurement rather than assertion.

See [the label lattice](../reference/label-lattice.md).
