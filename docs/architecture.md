---
title: Architecture
description: How Pharos fits together, from the generator that writes the reports to the agent that learns from them, and what each module does.
---

# Architecture

Pharos writes a made-up world of reports, labels every one, and follows what an AI agent
may learn from them. This page shows the path and names the module behind each step.

## The core problem

An agent that learns from one person picks up two kinds of knowledge. Some can go to every
other agent, and some has to stay with that person. Deciding which is which takes data
with labels that say who may read what.

Public datasets do not have such labels. At best they carry one ladder of sensitivity,
where any two labels can be compared. Real access rules are not a ladder, because two
people at the same level can each be cleared for sources the other may not see. Pharos
writes reports that carry labels of [this kind](reference/label-lattice.md), and it knows
the right answer to every question it asks about them.

## The pipeline

```mermaid
flowchart TB
    accTitle: The Pharos pipeline
    accDescr: A seeded generator makes synthetic events; the label lattice labels them; the shortcut gate measures what surface features alone predict; the provenance router sends an item to the shared fleet adapter only when the release gate clears its label, and otherwise keeps it in the holder's personal adapter; robust aggregation combines the shared adapter's updates.
    Gen["Synthetic event<br/>generator"] -->|seeded| Lat["Label lattice"]
    Lat -->|labelled items| Gate["Shortcut gate"]
    Gate -->|surface baseline| Router["Provenance<br/>router"]
    Router --->|stays local| Personal["Personal<br/>adapter"]:::model
    Router -->|cleared| Shared["Shared<br/>adapter"]:::model
    Shared -->|updates| Agg["Robust<br/>aggregation"]
    class Gen,Lat,Gate,Router,Agg process
```

**Generate and label.** Everything follows from a seed. Each event has reports from
different sources, and the source decides the label.

**Gate.** The [shortcut gate](reference/gate.md) measures how well the answer can be guessed
from a report's shape alone. A corpus passes when that score is at most 0.72 and the same
probe was also run on shuffled labels.

**Route.** What a reviewer teaches goes to one of two places. The personal adapter never
leaves the person who holds it. The shared adapter takes only what the release gate clears
for everyone, without an approval, at the ceiling `OPEN[]`. A rejection with no correction
trains neither. Every decision is kept in a ledger in memory, with a SHA-256 digest of its
own. Routing looks at one item at a time, and [finding 11](findings/11-stream-leak.md) shows
what that misses over many items.

**Aggregate.** The shared adapter's updates are combined with one of seven rules, each
written from its own paper: `FedAvg`, `FedMedian`, `TrimmedMean`, `Krum`, `MultiKrum`,
`Bulyan` and `GeometricMedian`. A sign-flip attack and a Gaussian privacy mechanism are
there to test them. This part has been sized and not settled, and the paper quotes no
claim from it.

## Modules

| Module | What it does |
| :--- | :--- |
| [`pharos.labels`](reference/label-lattice.md) | Labels: who may read what, how labels combine, and when one may be lowered |
| `pharos.world` | The made-up world: a maritime watch, its officers' voices, and its facts |
| `pharos.scenario` | Reads and checks a watch written in TOML. The generator does not use one yet |
| `pharos.generate` | Writes the corpus from a seed and a configuration |
| [`pharos.gate`](reference/gate.md) | Measures how far surface clues get |
| `pharos.manifest` | The record of a corpus: version, seed, verdict and label counts |
| `pharos.tasks` | The questions, each with its sources and the label of its answer |
| `pharos.detect` | Finds which facts a text states, to label a summary by its content |
| `pharos.attribute` | The one place that calls a model |
| [`pharos.models`](models.md) | The list of known models, and which have been run |
| `pharos.validity` | Says when a score is too weak to quote |
| `pharos.provenance` | Stamps a result with its version, commit, machine and model |
| [`pharos.disclosure`](reference/disclosure.md) | Decides whether one answer may leave, and who may approve it |
| [`pharos.governance`](reference/governance.md) | Simulated fleets, what a server sees of them, and the rules that act on it |
| [`pharos.uncertainty`](reference/uncertainty.md) | Intervals for a score that varies by task and by run |
| [`pharos.export`](reference/corpus-schema.md) | Writes the corpus as JSON Lines |
| [`pharos.croissant`](releasing.md) | Writes the Croissant metadata |
| `pharos.telemetry` | Logs, traces and metrics through OpenTelemetry |
| [`pharos.web`](getting-started.md#visual-explorer-ui) | The explorer |
| `pharos.cli` | The commands `gate`, `export`, `models` and `serve` |

!!! note "What repeats exactly, and what does not"
    Generation and the gate run offline. No model is called outside `pharos.attribute` and
    the scripts under `scripts/`.

    The corpus is the same on every machine, bit for bit, so two people can talk about the
    same data. The gate's score is not quite. Between a laptop and a cluster node with the
    same library versions, 2 of 7 seeds differ by about 0.00001, because the math library
    picks different code for each processor. No verdict changes, since every score is far
    from the limit. `scripts/measure_gate_determinism.py` repeats the comparison.

## Why "Pharos"?

It is named after the Great Lighthouse of Alexandria. Many real lighthouses have a sector
light, which shows a different colour in each direction, so that a ship can tell where it
is from the colour it sees. A label works the same way:

* The level says how far out the light reaches.
* The need-to-know groups say in which directions it can be seen.
* Two people in different sectors are not ranked. They see different lights.

## Further reading

* [Findings](findings.md) has every measurement and the script that repeats it.
* [`RESEARCH.md`](https://github.com/ajbarea/pharos/blob/main/RESEARCH.md) covers the public
  corpora that come closest, and a checked citation for each outside claim.
* The design notes live with the
  [Federated Analyst Fleets](https://github.com/ajbarea/kourai-khryseai) research docs, in
  `pharos-testbed.md`.
