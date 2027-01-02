---
description: How to report a score that changes from task to task and from run to run, with an interval that does not claim more than the data shows.
---

# Reporting a noisy measurement

A model's score depends on which tasks it got, and sometimes on which run you look at.
`pharos.uncertainty` puts an interval on a score and keeps those two causes apart.

| Cause | Where it comes from | What makes it smaller |
| :--- | :--- | :--- |
| Between tasks | Some tasks are harder than others | More tasks |
| Within a task | The same prompt can give another answer on another run | More runs of each task. At temperature 0 with one pass it is usually small |

`variance_split` says how much of the spread comes from each, so you know which one is
worth paying for.

## One pass or a vote

An agent in the field answers once. A vote over several runs is a different thing with a
different score, so report the one that you will use:

```python
from pharos.uncertainty import summarize

m = summarize(trials, label="8-shot")
m.single_run.point  # what one pass is expected to score
m.consensus  # what a majority vote over the runs scores
m.consensus_gain  # the difference, which can be negative
```

The gain is negative when a model makes the same mistake every time, because the vote then
settles on the mistake.

## Count tasks, not calls

Five runs of one task are not five tasks. Treating them as separate makes the interval too
narrow, by about $\sqrt{k}$ for $k$ runs of each task. `cluster_bootstrap` draws whole tasks,
each with all of its runs.

## Do two conditions differ?

Use `resolves_difference(a, b)`. It asks whether the gap is larger than the interval on the
difference.

`resolves(a, b)` is a weaker test. It returns `False` when either interval covers the
other's score, so it can show that two results are not separated. It is not enough to
claim that they differ.

```python
from pharos.uncertainty import resolves_difference

resolves_difference(condition_a, condition_b)
```

[What these sizes can resolve](../findings/test-sizes.md) shows how large a difference each
number of tasks can show.
