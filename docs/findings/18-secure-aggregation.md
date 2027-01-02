---
description: Reliability can be worked out from masked sums. The server then does not see who answered what, and the labels come out the same. The failure is the same too when most of the fleet is wrong, and the sums still show how many people may read each kind of case.
---

# 18. The estimate moves under secure aggregation, and the cliff does not move with it

Reliability can be worked out from masked sums. The server then does not see who answered what, and the labels come out the same. The failure is the same too when most of the fleet is wrong, and the sums still show how many people may read each kind of case.

`scripts/measure_secure_reliability.py`, `results/secure_reliability.json`

This repository has carried one open problem since
[finding 13](13-reliability-tags.md).
[Finding 10](10-inherited-standards.md) needs contributor
identity to weight a fleet by reliability;
[finding 11](11-stream-leak.md)
shows identity is the leak; findings 12 and 13 close both ways of recovering the first
from the second *after* aggregation. The direction never tried was the other one:
compute the estimate **under** aggregation, so the per-analyst stream the attack reads
is never produced.

It works, and it is exact rather than approximate, because Dawid-Skene splits along
the seam a secure sum offers. Its M step is per contributor over that contributor's own
reports, so it runs locally and is never transmitted. Its E step needs a product over
contributors per task, which is a sum in logs, and a sum is what secure aggregation
reveals and all that it reveals. `pharos.secagg` supplies masked aggregation over a
64-bit ring and returns a `ServerView` with no per-client field on it; `pharos.inference`
supplies `federated_dawid_skene` on top.

**The port does not change the answer.** Across all ten fleet compositions, the largest
posterior disagreement between the federated and centralized estimators is
**3.8e-14**, with **zero** label disagreements and matching iteration counts.

| Wrong of 9 | Centralized | Federated | Posterior gap |
| --- | --- | --- | --- |
| 0-4 | 1.0000 | 1.0000 | ≤ 7.9e-15 |
| **5** | **0.6598** | **0.6598** | 3.8e-14 |
| 6-9 | 0.6598 | 0.6598 | ≤ 2.2e-15 |

**And the cliff does not move.** It sits at 5 of 9 under both, which was the prediction
stated before the run. That localises the problem, and the localisation is the finding:
the cliff is not a leak and not an artifact of pooling, it is **non-identifiability**.
Dawid-Skene's parameters are identified only up to a relabelling of the latent class,
and the tie-break the literature relies on is diagonal dominance, FedDS
(Dong, Zhu, Shang and Xue, *Information Sciences* 745:123425, 2026) assumes exactly
that in its Eq. (16). A fleet whose majority holds the wrong standard is the fleet
where that assumption is false.

!!! note "FedDS is the nearest relative, and it sits on the wrong side of the leak"
    FedDS brings Dawid-Skene to federated learning to weight clients by estimated
    reliability without a labelled public dataset at the server, which is the same
    problem this finding addresses. It runs EM **at the server** over each client's
    prediction vector on an unlabelled public set, so the server observes precisely the
    per-client stream finding 11 attacks, and the paper does not discuss secure
    aggregation. The contribution here is not the estimator, which is theirs and Dawid
    and Skene's; it is that the estimator can be computed with the server holding only
    sums, at no cost in accuracy, and that doing so leaves the identifiability failure
    exactly where it was.

## What the aggregate discloses anyway

Closing the naming channel opens a counting one. This section states it precisely
rather than claiming the protocol leaks nothing. Majority-vote initialization is a
per-task mean; a mean needs its denominator; that denominator is the number of analysts
who could read the task. Nobody is named. But a task's readership is decided by the join
of its sources, so **reading one headcount is reading, exactly and with no inference, how
many analysts are cleared for that join.**

Over a 200-analyst fleet, every distinct source-join in the stream yields an **exactly
correct** headcount, with no estimation error at all:

<!-- BEGIN GENERATED: secure-readership -->
| Sensitivity \| compartments | Read off the aggregate | True | Adversary's prior |
| --- | --- | --- | --- |
| 0 \| (none) | **200** | 200 | 200.00 |
| 1 \| SENSOR | **67** | 67 | 75.00 |
| 2 \| SENSOR | **43** | 43 | 50.00 |
| 2 \| LEGAL | **34** | 34 | 50.00 |
| 3 \| LIAISON | **32** | 32 | 25.00 |
| 3 \| PARTNER | **25** | 25 | 25.00 |
| 2 \| LEGAL,SENSOR | **19** | 19 | 25.00 |
| 3 \| LIAISON,SENSOR | **15** | 15 | 12.50 |
| 3 \| LEGAL,PARTNER | **10** | 10 | 12.50 |
| 3 \| PARTNER,SENSOR | **10** | 10 | 12.50 |
| 3 \| LEGAL,LIAISON | **9** | 9 | 12.50 |
| 3 \| LEGAL,PARTNER,SENSOR | **6** | 6 | 6.25 |
| 3 \| LIAISON,PARTNER,SENSOR | **6** | 6 | 6.25 |
| 3 \| LEGAL,LIAISON,SENSOR | **5** | 5 | 6.25 |

14 of 14 joins yield an exactly correct headcount. Bold marks the exact ones; a row that stopped being exact would lose its bold here rather than in a sentence nobody reran.
<!-- END GENERATED: secure-readership -->

The prior column is what makes this a disclosure rather than a restatement of the fleet
size: clearances are drawn uniformly from the candidate space, so an adversary who knew
only the draw would expect 12.50 analysts on LEGAL+LIAISON and learns the answer is
exactly 9. The channel is **task-side rather than person-side** (it discloses the
fleet's clearance census, not who holds what) and on a watch floor "how many people
are read into LIAISON" is not obviously the safer of the two.

!!! warning "Stated as structure, not as a score"
    Finding 11's attack is not reported here at 0.000. Its input is the set of task
    identifiers appearing under each pseudonym, and under secure aggregation there are
    no pseudonyms, so the attack has no input rather than a poor one. Scoring an
    undefined observation as a defeated attack would credit the protocol with a
    measurement nobody made. What is measured is what replaces it.

    The masking is real and its cancellation is checked. Key agreement, threshold secret
    sharing for dropout recovery, and authentication are **not** implemented: they decide
    who may run the protocol and what happens when a client vanishes mid-round, neither
    of which changes what a server learns from a completed round, which is the quantity
    under study.
