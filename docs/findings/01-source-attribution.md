---
description: To learn which reports a summary rests on, you can remove one report at a time and watch for a change. When two reports say the same thing, removing either one changes nothing, so some summaries get the wrong label.
---

# 1. Leave-one-out attribution cannot produce a correct governed label

To learn which reports a summary rests on, you can remove one report at a time and watch for a change. When two reports say the same thing, removing either one changes nothing, so some summaries get the wrong label.

`scripts/measure_label_fidelity.py`

<!-- BEGIN GENERATED: label-fidelity -->
| Turns | Source recall | Source precision | Exact label | Leak | Creep |
| --- | --- | --- | --- | --- | --- |
| 40 | **0.705** | **0.942** | 33 | 4 | 3 |

Eight-source summarization turns under exact leave-one-out, 360 model calls. A wrong governed label on **7 of 40 turns (18%)**: 4 leak and 3 creep. Recall is what the ablation misses; precision is what it wrongly blames.
<!-- END GENERATED: label-fidelity -->

??? warning "Corrected 2026-07-30"
    First measured at n=8 on the corpus *before* the coverage fix in finding 3.
    Three claims did not survive remeasurement. A wrong label on **half** of turns
    is **33%** at n=24. **Always under-restrictive** is refuted: creep occurs in 2
    of 24. And the cited move to an **incomparable** label
    (`RESTRICTED[LIAISON,PARTNER,SENSOR]` to `PROTECTED[LEGAL]`) did not recur and
    should not be quoted. Source recall did reproduce, 0.618 against 0.62.

??? warning "Corrected again 2026-08-06, and the headline is generated now"
    The corpus was re-measured at n=40 on 2026-08-04 and the headline above was not
    updated, so the findings page carried the n=24 figures (61.8% recall, 97.6% precision,
    8 of 24 wrong) while the paragraphs below it quoted the n=40 ones. Both were on
    the page at once.

    A sentence that has now been wrong twice for the same reason should stop being a
    sentence, so the headline is a generated block and cannot drift from the artifact
    again. The direction of the correction is worth noting: the mechanism looks
    *better* at n=40 than at n=24 (18% wrong rather than 33%), and the finding stands
    either way, because it rests on leave-one-out being unable to produce a correct
    label at all rather than on how often it fails.

The cause is corroboration. Leave-one-out asks which single source is
load-bearing, and a fact reported through several channels has none: drop any one
copy and the fact survives in the others, so no source is blamed and none of their
labels enters the join. Corroboration is not an edge case in this domain, it is
what channels are for.

Read the precision alongside the recall. At 0.942 the ablation rarely blames a source
that did not contribute, it misses many of the ones that did. That asymmetry is
why the failure is mostly leak, and why a tenth of turns (4 of 40) receive a label that
under-protects their sources.

Leave-one-out is also the ceiling that cheaper estimators approximate, so nothing
faster repairs it. At 33 of 40 exactly correct it is not a **usable** labelling
mechanism, though the original "rules out the whole family" was stated more
strongly than 40 turns can support.

??? note "Re-measured 2026-08-03 on the corrected corpus, and once at the wrong n"
    Precision moved from 0.976 to **0.942** and recall from 0.618 to **0.705**; the
    outcome split is **33 exact, 4 leak, 3 creep of 40**. The shape is unchanged and is
    the durable part: still mostly leak, still creep in a small minority.

    This was first re-run at n=24, because `make results` said `--tasks 24` while the
    committed artifact was n=40: the documented way to regenerate the artifact could
    not reproduce it, which is now fixed and asserted in the test suite. That run
    reported a fifth leaking and **one incomparable label**, and on the strength of it
    this note briefly said the 2026-07-30 retraction of the incomparable claim was
    reversing. It is not. At the correct sample size no incomparable label appears, the
    retraction stands as written, and the apparent reversal was an artifact of a sample
    size nobody chose. Recorded rather than quietly deleted, because it is the second
    time in two days that a wrong `--tasks` produced a publishable-looking claim.

The replacement costs nothing: given what the output asserts, join the labels of
every source that *could* have asserted it. One detection pass, no ablation sweep.
When every fact in the output is detected and traces to a source, the label can only
be too strict, so the error direction is creep rather than leak. Outside that case it
can be too open: a fact in words the detector does not know, or one that no source
carries, adds nothing to the join. These runs do not measure how often that happens.
