---
description: Asking a model the same question several times in a row measured how it warms up, not how steady its answers are. A full second run of 30 cases gave the same answer on every one. A later run of 600 cases did not always repeat.
---

# 9. A measurement that repeats one prompt measures the wrong thing

Asking a model the same question several times in a row measured how it warms up, not how steady its answers are. A full second run of 30 cases gave the same answer on every one. A later run of 600 cases did not always repeat.

`scripts/measure_decode_stability.py`, `results/decode_stability.json`

!!! danger "Retracted and replaced 2026-08-01, same day it was published"
    This finding first claimed that **a single-pass score is not reproducible when
    the model reasons**, on the strength of 3 of 30 tasks disagreeing across
    identical calls. That claim is **false** and the measurement behind it was
    designed wrong. It is left here in corrected form rather than deleted, because
    the mistake is more useful than the original finding was.

The original probe called *one prompt* several times in a row and counted
disagreements. A real measurement calls each task *once*, in sequence. Those are
different experiments, and only the second one is the reproducibility question.

| Design | Rule stated, 8 tokens | Rule withheld, 320 tokens |
| --- | --- | --- |
| Repeat one prompt 3x | 0 / 30 | **4 / 30 (13.3%)** |
| Repeat the whole sweep | **0 / 30** | **0 / 30** |

The table is the 2026-08-01 run. The committed artifact, re-run on the corrected corpus
on 2026-08-04, has 1 of 30 where the table has 4, and the same zeros elsewhere.

**Single-pass measurements reproduce exactly.** Two complete sweeps, each task
called once in the same order, agree on every task in both decode regimes, and
produce identical accuracy.

**The 13.3% is a warm-up transition, not noise.** Following it produced the
mechanism: in every varied case the *first* call against a prompt differs and every
call after it is byte-identical. Five repeats of a summarization prompt gave
`[A, B, B, B, B]` on 3 of 3 varied prompts. So repeating one prompt measures the
cold-to-warm transition of a prefix cache and reports it as irreproducibility. A
real measurement never repeats a prompt, so every call is cold, and cold calls agree
with each other.

**What this cost, and what survives.** The retracted version was cited in a second
place before it was checked: finding 5's remeasurement warning attributed its
caution to a 10% instability that does not exist. What survives the correction is
worth keeping:

- **The between-task interval is real and was missing.** Thirty tasks is a small
  sample whatever the decode does, and finding 5's conditions genuinely do not
  separate ([see its table](05-in-context-learning.md)). That
  conclusion rests on sampling uncertainty across tasks, which the cluster bootstrap
  measures correctly and which no amount of reproducibility removes.
- **Finding 3b's correction stands entirely.** It was computed from single-pass
  artifacts by bootstrapping over tasks, and single-pass artifacts are now known to
  be exactly reproducible.
- **The cross-platform figure in the manuscript stands**, and its original reading
  was right. Two of 200 judgements changing across machines is a platform effect,
  measured under a decode that reproduces perfectly on one machine.

**What generalises.** Not a claim about temperature or decode length, but about
measurement design: *a probe that repeats one input is not measuring what a sweep
over many inputs will do*, and if the backend caches anything, the two differ
systematically rather than randomly. That is worth checking before reporting either.

!!! note "Where this leaves the uncertainty layer"
    `pharos.uncertainty` was built for the retracted claim and is kept, because the
    thing it actually measures (sampling uncertainty over tasks) was missing
    before and is still missing everywhere else. Its within-task component is now
    known to capture a cache transition rather than noise, and
    [its reference page](../reference/uncertainty.md) says so.
