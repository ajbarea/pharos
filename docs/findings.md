---
description: What was measured with Pharos, grouped by question, with a one-line answer for each finding and a link to its full record.
---

# Findings

Pharos asks whether a group of AI agents can learn from the people they work for without
giving away what those people are allowed to see. These are the answers so far. Each one
links to its full record, with the numbers, the script that made them, and every
correction.

!!! tip "If you read only four"

    An agent [copies its reviewer's wrong rule](findings/10-inherited-standards.md). What
    it shares can [name that reviewer's clearance](findings/11-stream-leak.md), even when
    every item passed the release check. A vote [hides a mistake that most of the fleet
    shares](findings/12-majority-cliff.md). Checking some cases does not repair the rest,
    but [holding back the affected ones](findings/28-withholding.md) does help.

<span id="the-findings-by-what-they-are-about"></span>

## Status: provisional

Read these as results from a testbed that is still being built.

- **One made-up world.** The reports, the analysts and their mistakes are all simulated.
  Only the [shortcut gate](reference/gate.md) has been run on public data too.
- **Small models.** Most of the model results come from one 3B or 7B model.
- **The reasons have held up better than the numbers.** Of the first three findings, two
  did not repeat at a larger size, and the third was withdrawn after a bug in the corpus.
- **Each result says whether it can be quoted.** [Measurement
  health](findings/measurement-health.md) lists the ones that cannot, and why.

The numbers in the titles give the order in which the findings were made. The groups below
follow the questions instead.

<!-- BEGIN GENERATED: findings-list -->
## Can an agent learn the rule?

### 3. A corpus bug, a retracted finding, and a real benchmark target

Our first result said the model could not do the task. The fault was ours, because most of the cases that matter were missing a fact the rule needs. With that fixed, the model is perfect when it is given the rule as a checklist and weak when it has to guess the rule. [Read finding 3](findings/03-corpus-bug.md)

### 3b. Over-escalation is universal, and scale does not fix it

<span id="these-numbers-are-not-bit-reproducible-and-the-corpus-is"></span>Six models were asked to judge cases without being told the rule. Every one caught all the real cases and raised false alarms on many ordinary ones. A bigger model did not help. [Read finding 3b](findings/03b-over-escalation.md)

### 4. Answerability and surface non-leakage pull against each other

Making sure every case can be answered also makes its outward shape easier to guess from. The two goals pull against each other, so the corpus reports how much its shape gives away instead of hiding it. [Read finding 4](findings/04-answerability.md)

### 5. In-context learning does not close the gap

<span id="5b-the-intervals-above-understate-the-uncertainty-measured-by-replication"></span><span id="5c-the-generator-defect-behind-5b-and-the-fix"></span><span id="5d-the-controlled-replication-and-what-it-settles"></span>Showing the model solved examples in the prompt does not teach it the rule. Eight examples do no better than none. [Read finding 5](findings/05-in-context-learning.md)

### 6. Gradient learning does close the gap, on clean labels

Training a small model on correct answers does teach it the rule that examples in the prompt could not. The test set was small, so a few errors could still hide. [Read finding 6](findings/06-fine-tuning.md)

## What does it learn from a reviewer?

### 7. Review is abundant; what it costs is correctness

Reviewers give an agent plenty of answers to learn from. What varies is whether those answers are right, and some corrections need someone with more authority than the reviewer. [Read finding 7](findings/07-analyst-review.md)

### 8. Being right and sloppy beats being wrong and careful

Working to the wrong rule costs more than being careless. A reviewer who asks for too little evidence but never slips teaches about as well as one with the right rule who slips often. [Read finding 8](findings/08-wrong-or-careless.md)

### 10. A fleet learns its analyst's standard, not the world's

<span id="at-fleet-scale-24-teachers-both-axes-crossed"></span>An agent trained on a reviewer's answers learns that reviewer's rule, mistakes included. It copies a wrong rule almost exactly and copies carelessness only in part. [Read finding 10](findings/10-inherited-standards.md)

## What does sharing give away?

### 1. Leave-one-out attribution cannot produce a correct governed label

To learn which reports a summary rests on, you can remove one report at a time and watch for a change. When two reports say the same thing, removing either one changes nothing, so some summaries get the wrong label. [Read finding 1](findings/01-source-attribution.md)

### 2. The design is bimodal on one policy ruling

Whether a fleet can share its verdicts hangs on one policy choice. If a yes-or-no answer may drop the need-to-know groups of the reports behind it, every verdict can be shared. If not, many cannot. [Read finding 2](findings/02-sharing-ruling.md)

### 11. The gate clears every item, and the stream still names the analyst

Every shared verdict can pass the release check on its own, and the set of cases a person worked on still gives away what they are cleared to see. Only the most highly cleared people were exposed. [Read finding 11](findings/11-stream-leak.md)

### 13. A reliability tag can replace identity, and the leak metric cannot tell you when

A tag for how reliable a contributor is can stand in for a name. If reliability goes along with clearance, the tag gives the clearance away, and the usual leak measure does not show it. [Read finding 13](findings/13-reliability-tags.md)

### 15. The standard privacy mechanism spends the budget on the wrong variable

Adding noise to the answers does not protect the analyst, because the attack never reads the answers. Noise on who took part does help, but the amount needed spoils most of the labels. [Read finding 15](findings/15-privacy-noise.md)

## Can a fleet see its own mistakes?

### 12. Reliability cannot be estimated without identity where it matters

A fleet can spot its odd ones out by comparing answers, without knowing who sent them. That stops working, all at once, when most of the fleet holds the same wrong rule. [Read finding 12](findings/12-majority-cliff.md)

### 16. The cliff is safe only because the fleets were drawn independently

Voting looks safe if analysts make their mistakes independently. People trained together tend to make the same ones, and then a wrong majority is far more likely. [Read finding 16](findings/16-shared-habits.md)

### 17. Adding item difficulty does not separate a hard case from a wrong analyst

It does not help to let the estimator say that some cases are just hard. A hard case and a reviewer with the wrong rule leave the same pattern in the answers. [Read finding 17](findings/17-hard-or-wrong.md)

### 18. The estimate moves under secure aggregation, and the cliff does not move with it

<span id="what-the-aggregate-discloses-anyway"></span>Reliability can be worked out from masked sums, so nobody sees who answered what, and the result is the same. The failure is the same too when most of the fleet is wrong. [Read finding 18](findings/18-secure-aggregation.md)

### 24. The crossing is a distribution over corpora, not a share, and "a majority" was nine analysts talking

Voting does not always fail at exactly half. In larger fleets the tipping point moves from corpus to corpus, so it is a range and not a fixed share. [Read finding 24](findings/24-tipping-point.md)

### 25. The cliff is not where we pointed the estimator, except at the crossing itself

Past the tipping point the wrong answer fits the votes at least as well as the right one, so a better starting guess does not rescue the estimate. Right at the tipping point it sometimes can. [Read finding 25](findings/25-starting-guess.md)

## What does it cost to repair them?

### 19. An authority of record repairs the cliff, and its price explodes

Someone who knows the right answers can rescue a fleet whose majority is wrong. The number of cases they must check climbs fast as more of the fleet is wrong, and it differs a lot from corpus to corpus. [Read finding 19](findings/19-authority-price.md)

### 20. Audit where the fleet splits, and the prediction that said otherwise

<span id="half-of-finding-19s-budget-was-unspendable"></span><span id="a-fallible-authority"></span>If an expert can check only some cases, the ones the fleet disagrees on are the best choice. That holds while the wrong rule is about how much evidence is enough, and it fails in the next finding. [Read finding 20](findings/20-where-to-audit.md)

### 21. The corpus the audit policy cannot handle, built on purpose

<span id="the-advantage-does-not-degrade-it-disappears-at-unanimity"></span>We built a fleet in which everyone ignores the same kind of source. Choosing cases by disagreement then stops working, because no disagreement is left. [Read finding 21](findings/21-blind-spot.md)

### 26. Findings 20 to 23 were measured on one corpus, and one of their headlines was that corpus

Several earlier results came from a single corpus. We repeated them on eight, and this page shows which ones hold. One headline did not. [Read finding 26](findings/26-eight-corpora.md)

## What if everyone makes the same mistake?

### 22. The trace a blind spot leaves after it stops leaving disagreement

A mistake the whole fleet shares still leaves a mark. Cases that rest on the ignored source are called routine too often, and a test on the summed votes shows which source it is. [Read finding 22](findings/22-blind-spot-trace.md)

### 23. Once the detector names the channel, provenance finds the corrupted items that are findable at all

Once the test names the ignored source, it also points to the wrong answers. Checking those cases first finds most of them, where choosing by disagreement finds few. [Read finding 23](findings/23-finding-the-slice.md)

### 28. The open problem, answered: detection converts into coverage, not into correction

When the whole fleet shares a mistake, checking some cases does not repair the others. Holding back the affected slice does help, at the price of publishing less. [Read finding 28](findings/28-withholding.md)

### 29. The shape of the error is visible from the aggregate, and it is cheap to read wrong

How much the summed votes spread out shows whether mistakes are shared or independent. The number is cheap to compute, and acting on it still picked the wrong response in some cases. [Read finding 29](findings/29-error-shape.md)

### 30. The blind spot with no name is detected the same, and located by the same signal read one-sided

A shared mistake can still be found when its source has no name. The same spread measure notices it and points to the affected cases. [Read finding 30](findings/30-unnamed-blind-spot.md)

## What does it cost to run, and can the numbers be trusted?

### 14. What the agent costs on the hardware it is meant to run on

The agent fits on an ordinary 8 GB graphics card. A round of sharing sends one small file, because only the added weights move and the base model stays put. [Read finding 14](findings/14-edge-cost.md)

### 9. A measurement that repeats one prompt measures the wrong thing

Asking a model the same question several times in a row measured how it warms up, not how steady its answers are. A full second run gave the same answer on every task. [Read finding 9](findings/09-repeated-prompts.md)

### 27. Four guards could be inverted with the suite still green, and coverage called them all covered

Four of our own safety checks could be turned upside down without any test failing, although every line was covered. Each one now has a test that notices. [Read finding 27](findings/27-inverted-guards.md)

### What these sizes can resolve

How big a difference each test size can show, and which claims rest on too few cases to settle. [Read the full page](findings/test-sizes.md)

### Measurement health

Which results may be quoted as evidence that something works, which may not, and why. [Read the full page](findings/measurement-health.md)
<!-- END GENERATED: findings-list -->

## Run them yourself

Most findings call no model. They rebuild the corpus from its seed and run on a laptop.
`make review` rebuilds finding 7 and `make linkage` finding 11. The
[README](https://github.com/ajbarea/pharos#what-has-been-measured) lists the command for
each of the others.

`make results` runs the five measurements that need a model, through Ollama. It is slow,
since finding 1 alone makes 360 model calls. Findings 3b, 6 and 10 were run on a
university cluster.

??? note "Which model and machine each finding used"

    Findings 1 to 3 and 5 were measured with `qwen2.5:7b-instruct` on an 8 GB RTX 3060
    Ti, finding 5 at 600 evaluation tasks. Finding 3b sweeps six models from 3B to 14B,
    and findings 6 and 10 fine-tune `Qwen2.5-3B-Instruct`. Both need a cluster A100.

    Findings 7 and 8 call no model. They rebuild the corpus from its seed and review
    verdicts already in `results/`, so both repeat exactly and run in CI. The same holds
    for finding 11, which depends only on the labels and on who can read what, and for
    findings 18 to 21. In those four the masked sums repeat bit for bit, and the estimate
    around them repeats to float precision. Finding 9 is about how to measure, and
    replaces an earlier version of itself.

    Every file in `results/` records the version, commit, platform, model and seed behind
    it. Numbers that depend on a model can differ between machines. The corpus does not.
