---
description: The simulated fleet, what a server sees of it, and the rules that pick or hold back answers, for testing a rule of your own.
---

# The governance kit

Findings 18 to 30 are measured with `pharos.governance`. It holds a fleet of simulated
analysts, the totals a server would see from them, the rules that pick or hold back answers
from those totals, and the statistics that read their shape. Use it to test a rule of your
own.

## What a rule may see

Every rule gets a `ServerObservation` and nothing else:

```python
from pharos.governance import ServerObservation, observe

view = observe(partitioned)  # per-task vote sums, contributor counts, EM posterior
view.votes["T-0007"]  # how many analysts called it significant
view.seen["T-0007"]  # how many reported on it at all
view.margin("T-0007")  # 0.0 is a dead heat, 1.0 is unanimity
```

| Field | What it is | Why a policy may read it |
| :--- | :--- | :--- |
| `votes`, `seen` | per-task sums | the secure-aggregation protocol already reveals them |
| `posterior` | the estimator's own output | the server holds it by construction |
| `evidence` | how much evidence a task shows | public corpus structure |
| `carries` | whether a task carries a named channel | public, and empty until a detector names one |

!!! danger "No field says which analyst said what"
    A real server under secure aggregation would not know that either. A rule that read it
    would give a good number that nobody could repeat in practice. A test checks that the
    field does not exist.

## Picking cases, and holding them back

There are five rules and one upper bound:

| Rule | Picks |
| :--- | :--- |
| `uniform` | At random. Any other rule has to beat this |
| `margin` | Where the votes are most split |
| `posterior` | Where the estimator is least sure |
| `consensus` | Where the votes agree most |
| `channel` | Where the source named by a detector was used |
| `oracle` | The wrong answers themselves. It reads the truth, so it is a bound and never a proposal |

```python
from pharos.governance import select, score, REPORT_BUDGET

held = select("channel", view, truth, REPORT_BUDGET, seed=4242)
cell = score(n_blind=9, slip_rate=0.0, policy="channel", withheld=held, pool=pool, wrong=wrong)
cell.risk  # errors among labels still published
cell.coverage  # how many labels are published at all
```

!!! warning "Always read the two numbers together"
    Holding an answer back removes its error by removing the answer. `risk` without
    `coverage` makes that look like a repair. This project published that mistake twice
    before `Outcome` kept the two apart (`mechanical` and `corrected`).

`beats_every_draw` is the comparison to use against `uniform`: a targeted rule must beat
the *best* of the random draws. Beating their median could be luck.

## Reading the shape of the error

```python
from pharos.governance import dispersion

spread = dispersion(view, evidence, draws=2000, seed=7)
spread.index  # ~1 under independent error, above 1 when part of it is shared
spread.p_value  # against a binomial null simulated at each stratum's own rate
```

Take the tasks that show the same amount of evidence. Analysts who follow one rule give
them the same answer, so if they only slip now and then, the vote totals spread the way coin
flips do. A wrong rule that many of them share makes the totals spread more. The index needs
no name for the source, no list of who said what, no right answers and no healthy fleet to
compare with.

!!! info "Undefined is not clean"
    A fleet that never disagrees leaves no variance to compare against, and `index` is
    `None` and not low. There is no evidence either way.

!!! danger "Use enough draws"
    With `m` draws the p-value cannot go below 1/(m+1). If that is above your threshold,
    the test says "not significant" for every input, even the ones it was built to catch.
    The measurement checks this when it runs. Do the same if you lower `draws`.

## When a corpus cannot host the experiment

```python
from pharos.governance import assert_channel_usable, ChannelUnusableError

try:
    check = assert_channel_usable(tasks)
except ChannelUnusableError as refusal:
    ...  # this draw cannot support a blind-spot experiment
```

A blind-spot experiment needs a source that is not tied to how hard a task is, and some
corpora have none. The library then raises an error, and each script ends with exit code
`3`. A sweep uses that code to tell a corpus that cannot host the experiment from a run
that crashed.
