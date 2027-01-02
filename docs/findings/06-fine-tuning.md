---
description: Training a small model on correct answers taught it the rule. It made no mistake on 60 new cases, which is too few to rule out a small error rate.
---

# 6. Gradient learning does close the gap, on clean labels

Training a small model on correct answers taught it the rule. It made no mistake on 60 new cases, which is too few to rule out a small error rate.

`scripts/train_adapter.py`, `results/adapter_learnability.json`

Finding 5 ended by saying the adapter experiment was the thing that decides. It has
now run: a LoRA fine-tune of Qwen2.5-3B-Instruct on an A100-40GB, rank 16, three
epochs over 1,140 training tuples, evaluated on 60 held-out tasks.

<!-- BEGIN GENERATED: fine-tuning -->
| | Accuracy | Majority | Precision | Recall | F1 | Unparsed |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 0.333 | 0.700 | 0.367 | 1.000 | 0.537 | 9 / 60 |
| **Adapter** | **1.000** | 0.667 | 1.000 | 1.000 | **1.000** | 0 / 60 |
| Ceiling (rule stated, checklist) | | | | | 1.000 | |
<!-- END GENERATED: fine-tuning -->

**The rule is gradient-learnable where in-context examples reached none of it.**
That is the substantive result. The withheld rule, the task and the ceiling are the same
as in finding 5. The model is not: finding 5 used Qwen2.5-7B-Instruct, so the mechanism is
not the only thing that changed.

The result file keeps only the F1 of the ceiling, so its other cells are blank.

Four things that keep this honest:

- **The split is clean, and this was verified rather than assumed.** One task per
  event, so an index split is an event split: zero event overlap, zero exact-text
  overlap between evaluation and training, and zero duplicate texts corpus-wide.
  A perfect score is the shape of a leak, so the leak was the first thing checked.
- **The score is saturated, and saturation is not the same as certainty.** Zero
  errors in 60 bounds the true error rate only at 5% by the rule of three, and a
  ceiling cannot rank anything above it. `pharos.validity` now flags this
  automatically; it did not before, and the gap was found by this run passing every
  existing check while plainly deserving a caveat.
- **The base row is worse than it looks and should not be quoted alone.** It sits
  below its own majority floor and left 9 of 60 answers unparsable, both of which
  the validity checks flagged at runtime. Its majority floor is also too high in the
  table. An answer that cannot be read was counted as if its case were routine, which
  gives 0.700 where the 60 cases give 0.667
  ([#142](https://github.com/ajbarea/pharos/issues/142)). The base model is far below both. It is a fair starting point for a delta,
  not a measurement of the model.
- **Clean labels are not analyst decisions.** The training signal here is the
  generator's ground truth. The design's actual premise is learning from accept,
  revise, and reject: indirect, noisier, and far less abundant. This result
  removes the *capability* objection and leaves the *supervision* question
  untouched, which is the next experiment rather than a conclusion of this one.
