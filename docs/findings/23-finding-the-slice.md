---
description: Once the test names the ignored source, it also points to cases that are probably wrong. When the whole fleet ignored that source, most of the cases picked this way were wrong, and few of those picked by disagreement were. If a few analysts still use the source, disagreement can find them too.
---

# 23. Once the detector names the channel, provenance finds the corrupted items that are findable at all

Once the test names the ignored source, it also points to cases that are probably wrong. When the whole fleet ignored that source, most of the cases picked this way were wrong, and few of those picked by disagreement were. If a few analysts still use the source, disagreement can find them too.

<!-- BEGIN GENERATED: audit-hits -->
<figure class="chart chart-groups">
<p class="chart-title">Share of 20 checked cases that were really wrong, by how they were picked</p>
<p class="key"><span class="p-margin">where the fleet disagrees</span> <span class="p-channel">where the ignored source was used</span> <span class="p-uniform">at random</span></p>
<div class="groups"><div class="group"><p>7 of 9 ignore it</p><ul><li class="p-margin"><span class="track"><i class="bar" style="width:100.00%"></i></span><span class="value"><b>100%</b></span></li><li class="p-channel"><span class="track"><i class="bar" style="width:100.00%"></i></span><span class="value"><b>100%</b></span></li><li class="p-uniform"><span class="track"><i class="bar" style="width:10.00%"></i></span><span class="value"><b>10%</b></span></li></ul></div><div class="group"><p>8 of 9 ignore it</p><ul><li class="p-margin"><span class="track"><i class="bar" style="width:100.00%"></i></span><span class="value"><b>100%</b></span></li><li class="p-channel"><span class="track"><i class="bar" style="width:100.00%"></i></span><span class="value"><b>100%</b></span></li><li class="p-uniform"><span class="track"><i class="bar" style="width:10.00%"></i></span><span class="value"><b>10%</b></span></li></ul></div><div class="group"><p>9 of 9 ignore it</p><ul><li class="p-margin"><span class="track"><i class="bar" style="width:15.00%"></i></span><span class="value"><b>15%</b></span></li><li class="p-channel"><span class="track"><i class="bar" style="width:100.00%"></i></span><span class="value"><b>100%</b></span></li><li class="p-uniform"><span class="track"><i class="bar" style="width:10.00%"></i></span><span class="value"><b>10%</b></span></li></ul></div></div>
<figcaption>One corpus. Over the 7 corpora that can host this test, picking by the ignored source finds 75% to 100% when the whole fleet ignores it.</figcaption>
</figure>
<!-- END GENERATED: audit-hits -->

`scripts/measure_blind_spot.py`, `scripts/measure_audit_policy.py`,
`results/blind_spot.json`

[Finding 21](21-blind-spot.md) ends with
every deployable audit policy at chance on a unanimously blind fleet, because all of
them read *disagreement* and unanimity is its absence.
[Finding 22](22-blind-spot-trace.md)
supplies the input that was missing: it says **which channel** is being discounted,
from the per-task sums the aggregator already holds. This wires the second into the
first.

**The policy.** Select tasks that carry the named channel, deepest evidence first. It
reads two things, both public corpus structure and both already read by finding 22's
detector: which tasks carry the channel, and how many defining facts each shows. It
never touches ground truth or the per-analyst stream, so it stays inside finding 20's
deployability rule.

Evidence depth is not decoration. Carrying the channel is necessary and not sufficient:
 the first version of this policy selected on provenance alone and landed **0.50**
of its audit on corrupted tasks, against uniform's 0.10. A blind analyst only flips a
verdict where the discounted channel was doing the work, which in this corpus is the
high-evidence end: the affected slice sits at 3.00 defining facts against a corpus mean
of 1.75.

**At the unanimity where every other deployable policy is at chance, it ties the
oracle.** Share of a 20-item audit landing on a corrupted task, at nine of nine blind:

<!-- BEGIN GENERATED: audit-hits-at-unanimity -->
| `uniform` | `margin` | `posterior` | `consensus` | `channel` | `oracle` |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 0.15 | 0.20 | 0.15 | **1.00** | 1.00 |
<!-- END GENERATED: audit-hits-at-unanimity -->

!!! warning "Finding every one of them is not repairing any of them"
    At a 20-item budget the channel policy drives `remaining_errors` to **zero**: every
    corrupted label in the corpus is correct afterwards, and agreement reaches 1.000.
    And `corrected` stays at **zero**, because not one *unanchored* label changed. The
    authority overrode the twenty items it ruled on, and the estimator learned nothing
    from any of them.

    **The oracle does exactly the same thing**, and that is the load-bearing half. An
    obstacle that defeats a policy handed the ground truth is not a selection problem,
    so no better selection rule closes it. What this finding delivers is the *selection*
    half of "what to do once the detector fires": you can now find the corrupted items
    in the regime where finding 21 said you could not. What remains open is whether
    anything can be learned from them, and the evidence here is that in this regime
    nothing can.

    Quoted without that paragraph, this reads as a solution. It is half of one.

!!! danger "Corrected 2026-08-07: the 1.00 below is this corpus, not this policy"
    Every number in this finding is measured on one corpus draw.
    [Finding 26](26-eight-corpora.md)
    sweeps eight. The channel policy recovers **0.75 to 1.00** across the seven draws that
    can host the experiment, and reaches 1.00 on the committed corpus alone. On five of
    the seven **the oracle itself does not find everything**, so no policy could have.

    The bound-tying claim nearly survives (six draws of seven) and at one draw the
    policy scores 0.90 where the oracle finds all of them, so it loses to the bound there
    rather than tying it.

    What survives unchanged is the comparison: every policy reading disagreement sits at
    or below 0.25 in every draw, so provenance's advantage is robust even where its
    absolute score is not. **Quote the range and the contrast, never the 1.00.**

**Scope condition, carried with the number every time.** The policy ties the oracle
*because* the corrupted slice in this corpus is exactly "carries the channel, and shows
deep evidence" by construction: the same shape of condition
[finding 20](20-where-to-audit.md) has to
carry. The claim that travels is conditional: **when a wrong standard follows an
observable partition of the corpus, audit that partition.** A shared error that follows
no observable partition leaves no trace for finding 22 to detect and no handle for this
policy to grip.
