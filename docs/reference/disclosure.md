---
description: How Pharos decides whether one answer may leave, with three outcomes, a reason for each, and who may approve what is held back.
---

# The release decision

An agent made an answer from several labelled reports. May that answer be shared?
`pharos.disclosure` gives one of three outcomes and the reason for it:

| Outcome | Meaning |
| :--- | :--- |
| `RELEASE` | It may leave now, and nobody has to look at it |
| `APPROVAL` | It may leave if someone with the missing need-to-know group agrees |
| `WITHHOLD` | It may not leave, and nobody here can approve it |

The middle one is there because a missing group is a decision a person can make. A plain
yes or no would block those answers for good.

## The order of the checks

```mermaid
flowchart TD
    accTitle: The release decision
    accDescr: A label, its purpose and the aggregator ceiling go through four checks, most binding first. A prohibited purpose is withheld. A declassified label under the ceiling is released. Otherwise a capacity that cannot be declassified is withheld, a level above the ceiling is withheld, and what is left, a missing compartment, goes to approval.
    %% motion: IN purpose ceiling capacity level L A
    IN["Label + purpose<br/>+ ceiling"]
    subgraph purpose ["1 · Purpose"]
        direction LR
        P["Purpose prohibited?"] -->|yes| WP["WITHHOLD<br/>purpose"]:::critical
    end
    subgraph ceiling ["2 · Ceiling"]
        direction LR
        D["Under the ceiling,<br/>once declassified?"] -->|yes| R["RELEASE"]:::good
    end
    subgraph capacity ["3 · Capacity"]
        direction LR
        C["Capacity can be<br/>declassified?"] -->|no| WC["WITHHOLD<br/>capacity"]:::critical
    end
    subgraph level ["4 · Level"]
        direction LR
        L["Level above<br/>the ceiling?"] -->|yes| WL["WITHHOLD<br/>level"]:::critical
        L -->|no| A["APPROVAL<br/>compartment"]:::warning
    end
    IN --> purpose
    purpose -->|no| ceiling
    ceiling -->|no| capacity
    capacity -->|yes| level
```

The checks run with the hardest limit first. An answer that fails several of them reports
the one that no approval can lift.

| Reason | Outcome | When |
| :--- | :--- | :--- |
| `RELEASABLE` | `RELEASE` | It passed every check |
| `COMPARTMENT_NOT_HELD` | `APPROVAL` | The receiver lacks a need-to-know group |
| `LEVEL_ABOVE_CEILING` | `WITHHOLD` | Its level is above the receiver's limit |
| `CAPACITY_NOT_DECLASSIFIABLE` | `WITHHOLD` | Its form, such as free text, may not be lowered |
| `PURPOSE_PROHIBITED` | `WITHHOLD` | The owner of the data ruled out this use |

## What the answer will be used for

Clearance asks who may read something. Purpose asks what the reading is for, and the same
label can get a different outcome for a different use:

```python
from pharos.disclosure import ProhibitedUse, Purpose, ReleasePolicy, decide

policy = ReleasePolicy(
    declassification=DROP_COMPARTMENTS,
    prohibited=frozenset({ProhibitedUse(Compartment.LEGAL, Purpose.FLEET_TRAINING)}),
)

# Evaluating same label under different operational purposes:
decide(label, ceiling, policy, purpose=Purpose.FLEET_TRAINING).disposition  # WITHHOLD
decide(label, ceiling, policy, purpose=Purpose.INCIDENT_REVIEW).disposition  # RELEASE
```

A ban is checked against labels and not against sources. A record whose labels never name
the banned group is not caught, so the ban is only as good as the labels before it.

## `decide` or `admit`

Use `decide` on the label of the sources. It applies the policy and gives the label the
answer leaves with. Use `admit` on an answer that already has its released label. Running
`decide` on that one would lower it twice.

## Checked cases

`src/pharos/cases/disclosure.json` holds worked cases, each with its expected outcome
written down:

```bash
uv run python -m pytest tests/test_disclosure.py -q
```
