---
description: Every shared verdict can pass the release check on its own, and the set of cases a person worked on can still give away what they are cleared to see. In our simulation this exposed most of the people with the highest clearance, and nobody else.
---

# 11. The gate clears every item, and the stream still names the analyst

Every shared verdict can pass the release check on its own, and the set of cases a person worked on can still give away what they are cleared to see. In our simulation this exposed most of the people with the highest clearance, and nobody else.

<!-- BEGIN GENERATED: stream-leak -->
<figure class="chart chart-bars">
<p class="chart-title">Share of people whose groups could be worked out, by clearance</p>
<ul class="rows">
<li><span class="name">Open <small>66 people</small></span><span class="track"><i class="bar" style="width:0.00%"></i></span><span class="value"><b>0%</b></span></li>
<li><span class="name">Internal <small>48 people</small></span><span class="track"><i class="bar" style="width:0.00%"></i></span><span class="value"><b>0%</b></span></li>
<li><span class="name">Protected <small>36 people</small></span><span class="track"><i class="bar" style="width:0.00%"></i></span><span class="value"><b>0%</b></span></li>
<li><span class="name">Restricted <small>50 people</small></span><span class="track"><i class="bar" style="width:82.00%"></i><i class="whisker" style="left:70.00%;width:22.00%"></i></span><span class="value"><b>82%</b></span></li>
</ul>
<figcaption>The attack reads no report and no answer. It sees only which cases each person worked on. The thin line is the 95% interval.</figcaption>
</figure>
<!-- END GENERATED: stream-leak -->

`scripts/measure_fleet_linkage.py`, `src/pharos/fleet.py`, `results/fleet_linkage.json`

Every release gate in Pharos decides one item at a time. `shared_eligible` asks whether *this*
entry may train an adapter released at a ceiling; `disclosure.decide` asks whether
*this* derived label may leave and on whose authority. Both are correct at what they
do, and neither is asked the question the design's motivating claim actually turns
on: whether a fleet can learn across analysts **without leaking what any analyst
works on**.

A fleet does not disclose an item. It discloses a stream, and a stream carries
something no item in it carries: the set of tasks a contributor was able to weigh
in on at all. That set is a function of the contributor's clearance, because an
analyst can only decide what an analyst can read.

The attack reads **no content**: not the report text, not the verdict, not the
released label. It sees only which task identifiers appear under a pseudonym, and
matches that against what each of the 16 candidate compartment sets would have been
able to reach. That is the sharpest available form of the claim, because there is no
text in it to redact and no capacity to lower. "Reads no content" is enforced rather
than asserted: a test flips every verdict in the stream and requires the attack's
output to be unchanged, so a future edit that lets content reach the scorer fails the
build.

200 tasks, a fleet of 200 analysts drawn from the full clearance space, every item in
the stream already approved by the per-item gates.

<!-- BEGIN GENERATED: linkage-rulings -->
| Ruling | Contributions | Compartment set recovered | Mean anonymity set |
| --- | --- | --- | --- |
| shed compartments | 6,606 | **0.205** [0.150, 0.265] | 9.98 |
| keep compartments | 400 | 0.000 [0.000, 0.000] | 16.00 |
<!-- END GENERATED: linkage-rulings -->

Guessing the fleet's most common beat scores 0.105, and the interval excludes it, so
the attack is doing real work. But the aggregate is the least interesting number here.

!!! warning "Every number in this finding is a lower bound"
    These are what *our* attack recovers, not what is recoverable. An attack result
    bounds leakage from below and never from above: a better adversary, a richer
    auxiliary corpus, or a scheme that exploits content as well as participation would
    recover at least this much and possibly more. The honest reading of 0.205 is "at
    least 0.205", and of a control that drives recovery to 0.000 is "this attack is
    defeated", which is a weaker statement than "the channel is closed".

    That distinction is not hypothetical here.
    [Finding 13](13-reliability-tags.md)
    exhibits a scheme this attack scores at 0.000 while clearance leaks in aggregate at
    0.820, so the repository already contains a case where a zero from this metric meant
    nothing. Read every 0.000 below as "not by this route".

**Identifiability is not spread evenly across the fleet. It concentrates on exactly
the analysts with the most to protect.**

<!-- BEGIN GENERATED: linkage-levels -->
| Contributor's own clearance | n | Recovered | Mean anonymity set |
| --- | --- | --- | --- |
| OPEN | 66 | 0.000 [0.000, 0.000] | 16.0 |
| INTERNAL | 48 | 0.000 [0.000, 0.000] | 12.0 |
| PROTECTED | 36 | 0.000 [0.000, 0.000] | 7.0 |
| RESTRICTED | 50 | **0.820** [0.700, 0.920] | 2.3 |
<!-- END GENERATED: linkage-levels -->

The mechanism is structural rather than statistical. Of the 64 candidate clearances,
only **17 produce distinct reachable task sets**, and 12 of those 17 belong to
exactly one compartment set while a single set is shared by all 16. A cleared analyst
can reach the rare, heavily compartmented tasks, and those tasks are diagnostic; an
uncleared one reaches only the handful of uncompartmented tasks everyone reaches, and
is hidden in the whole candidate space. The pattern holds across five fleet draws
(RESTRICTED 0.720 to 0.820, every other level exactly 0.000), so it is not an artifact
of one sample.

**Nor of one corpus.** Across five corpus seeds the reachable-set *sizes* differ
substantially, yet the collapse structure and the recovery rate are identical to three
decimals. That is not a coincidence and not a bug: which compartment sets are mutually
distinguishable is a property of the label lattice and the channel-to-compartment
mapping, not of which events happened to be generated. It becomes so once the corpus
is large enough to populate every compartment cell, which the saturation grid puts at
**150 events**:

<!-- BEGIN GENERATED: linkage-saturation -->
| Events | Structures across 5 corpus seeds | Recovery |
| --- | --- | --- |
| 20 | 5 distinct | 0.095 to 0.125 |
| 40 | 5 distinct | 0.095 to 0.205 |
| 80 | 2 distinct | 0.205 |
| **150** | **1** | **0.205** |
| 200 | 1 | 0.205 |
| 400 | 1 | 0.205 |
<!-- END GENERATED: linkage-saturation -->

Two consequences. The headline runs at 200 events, above saturation, so it measures
the lattice rather than a draw. And a small corpus **understates** the leak or
matches it, and never overstates it, which is the safe direction but means a short run cannot be
quoted as reassurance. It also settles which uncertainty belongs on the number: the
interval is over the fleet, because the fleet is the only thing being sampled.

A tie is scored as a failure to identify, never as a hit. That is why three of the
four rows are exactly zero: an adversary left choosing among seven candidates has not
named anyone, and crediting the tie-break for a coin flip would report a convention as
a result.

**The controls, each priced in the training volume it destroys.**

<!-- BEGIN GENERATED: linkage-controls -->
| Mitigation | Recovered | Mean anonymity set | Volume kept | Analysts silenced |
| --- | --- | --- | --- | --- |
| no mitigation | 0.205 | 9.98 | 100.0% | 0 |
| k-anonymity, k=10 | 0.205 | 9.98 | 98.7% | 0 |
| k-anonymity, k=25 | 0.110 | 10.27 | 83.1% | 0 |
| k-anonymity, k=50 | **0.000** | 13.32 | 20.2% | 0 |
| k-anonymity, k=100 | **0.000** | 16.00 | 6.1% | 0 |
| suppress rarest 25% | 0.110 | 10.27 | 92.0% | 0 |
| suppress rarest 50% | **0.000** | 11.56 | 74.5% | 0 |
| suppress rarest 75% | **0.000** | 12.46 | 42.4% | 0 |
| subsample p=0.5 | 0.170 | 9.28 | 51.1% | 23 |
| subsample p=0.2 | 0.100 | 8.40 | 19.3% | 64 |
| subsample p=0.05 | 0.040 | 6.37 | 4.7% | 116 |
| pool every analyst | **0.000** | 200.00 | 100.0% | 0 |

Bold marks a mitigation that drives recovery to zero. The guessing prior is 0.105, so a row at or below it has closed *this* attack; read the volume and silenced columns for what that cost. Contributions under the two rulings are 6,606 when compartments are shed and 400 when they are kept.
<!-- END GENERATED: linkage-controls -->

??? warning "Corrected 2026-08-06: every cell of this table had drifted"
    The control ladder was hand-typed and had gone stale against the artifact in almost
    every column. Contributions were published as 7,053 and 1,000 where the measurement
    says 6,606 and 400; k=25 and the rarity rows were wrong in recovery, anonymity and
    volume; subsampling at p=0.5 silenced 23 analysts rather than 5, and at p=0.05 it
    silenced 116 rather than 108.

    Nothing in the argument moved, and that is the uncomfortable part. Every conclusion
    below still follows: small-k anonymity is a no-op, only the settings that destroy
    most of the volume close the attack, and pooling closes it at no volume cost while
    destroying what the fleet is for. A table can be wrong in every cell and still
    support its own conclusions, which is precisely why the conclusions cannot be the
    thing that checks it. The ladder is generated now.

Three things fall out of that table, and all of them are statements about this attack
rather than about the channel.

**Textbook k-anonymity at a small k is a no-op**, because in a fleet of 200 even a
rare clearance cell has several holders: k=10 changes nothing and costs almost
nothing. It only bites at k=50, where it takes 79.8% of the training data with it.
Choosing the threshold by rank instead of as an absolute count reaches the same
protection for a third of that cost (25.5% of the volume against 79.8%), and is
the version worth deploying.

**Subsampling is dominated on both axes.** At p=0.05 it still leaks while destroying
95% of the volume and silencing 116 of 200 analysts. It removes contributions
uniformly when the identifying signal is concentrated in the rare ones. (This was our
first guess at the mechanism and it was wrong: we assumed the signal lived in the
*pattern of absences* and would survive suppression of rare tasks. Suppressing the
rarest half drives recovery to zero, so it does not.)

**Pooling contributors is total and free.** Recovery goes to zero, the anonymity set
becomes the whole fleet, and not one training example is lost. The reason it costs
nothing is structural to the design rather than lucky: personalization is the part
that stays local, so the shared side never needed to know who sent what. The cost
that remains is the secure-aggregation protocol itself, which is real engineering and
is not modelled here.

**The tension this creates with finding 10.** Finding 10 concluded that the
mitigation for learning a wrong standard is annotator-reliability weighting, which
*requires annotator identity retained through training*. This finding says annotator
identity is exactly what makes the leak attributable to a person. The two mitigations
are in direct conflict, and the conflict is not resolvable by tuning: one wants a
per-contributor weight and the other wants no per-contributor anything. Naming it is
worth more than picking a side, and the design owes an answer: most likely a
reliability estimate computed under the same secure aggregation that hides the
identity, which neither finding measures.

**What this means for the design.** A disclosure gate that certifies items is not a
privacy mechanism for a fleet, and no amount of per-item correctness makes it one.
The ruling that makes federation viable at all
([finding 2](02-sharing-ruling.md)) is the same ruling that
opens this channel: shedding compartments takes contributions from 400 to 6,606 and
recovery from 0.000 to 0.205. Privacy and utility here are one knob, not two, and it
is the knob finding 2 already identified as the design's hinge.

!!! note "What this does not settle"
    One corpus, one adversary, and a clearance-recovery attack rather than a
    membership or reconstruction attack. The adversary is given the corpus's label
    structure, which is honest for a published benchmark and generous for a deployed
    system. Analysts are parameterised clearances, not people, and a real watch floor
    would show correlations between beat and workload that this does not model:
    every one of which would make the attack easier, not harder. Nothing here measures
    a trained model: the leak is in the contribution stream, upstream of any gradient.

    **The load-bearing assumption is that the aggregator can tell which task a
    contribution concerns.** That holds when the federation unit is a labeled example,
    which is this design's premise and the reason its disclosure gate operates on
    content at all. It does *not* hold when only gradients are shared, and the
    established federated-inference attacks target that gradient channel instead. So
    this result does not transfer to gradient-only federation, and the gradient-channel
    attacks do not transfer here. Naming the channel is the whole of the claim.
