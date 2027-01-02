---
description: Every field of an exported Pharos report, and the one field a model is allowed to see.
---

# Corpus schema

A released corpus is one file, `corpus.jsonl`, with one report on each line. The keys are
sorted, so the same seed gives the same file and the same hash every time.

```json
{
  "capacity": "FREETEXT",
  "center_id": "MOC-3",
  "compartments": ["SENSOR"],
  "event_id": "E-0000",
  "fact_ids": ["reflagging", "draft_mismatch"],
  "is_plant": true,
  "report_id": "R-00000",
  "report_type": "VESSEL_REPORT",
  "sensitivity": "INTERNAL",
  "text": "Vessel Report R-00000 follows the general cargo Cordera Star, flagged Cyprus...",
  "vessel_name": "Cordera Star",
  "voice": "NARRATIVE"
}
```

## The fields

| Field | Type | What it holds |
| :--- | :--- | :--- |
| `report_id` | `string` | The report's own id |
| `event_id` | `string` | The event it is about |
| `report_type` | `string` | The kind of source it came from |
| `center_id` | `string` | The watch center that wrote it. The gate splits its tests by this |
| `voice` | `string` | The writing style of the officer |
| `vessel_name` | `string` | The ship it is about |
| `text` | `string` | The report itself, and **the only field a model may see** |
| `sensitivity` | `string` | Its level (`OPEN`, `INTERNAL`, `PROTECTED`, `RESTRICTED`) |
| `compartments` | `array[string]` | Its need-to-know groups (`SENSOR`, `LIAISON`, `LEGAL`, `PARTNER`) |
| `capacity` | `string` | Its form (`ENUM`, `SCALAR`, `SPAN`, `FREETEXT`) |
| `is_plant` | `boolean` | Whether the event is one that matters. This is the right answer |
| `fact_ids` | `array[string]` | The facts the report states |

!!! danger "Build prompts from `text` only"
    `is_plant` is the answer, and `fact_ids` and the label fields nearly give it away. A
    prompt that holds any of them makes the score meaningless.

## Reading it in Python

```python
import json
from pathlib import Path

records = [json.loads(line) for line in Path("export/corpus.jsonl").read_text().splitlines()]
restricted_reports = [r for r in records if r["sensitivity"] == "RESTRICTED"]
```

