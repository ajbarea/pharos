---
description: How to export a corpus with its manifest and Croissant metadata, and how anyone can check that two copies are the same.
---

# Releasing a corpus

One command writes the corpus and the files that describe it:

```bash
uv run python -m pharos.cli export --seed 7 --events 400 --out export/
```

| File | What it holds | More |
| :--- | :--- | :--- |
| `corpus.jsonl` | The reports | [Corpus schema](reference/corpus-schema.md) |
| `manifest.json` | The seed, the configuration, the gate's verdict and the label counts | `pharos.manifest` |
| `croissant.json` | Croissant metadata, which dataset search tools read | `pharos.croissant` |

The command writes nothing when the corpus fails [the shortcut gate](reference/gate.md).

## Checking that two copies are the same

The version, commit, seed and configuration decide every byte of a release. The `sha256` in
`croissant.json` is the hash of `corpus.jsonl`, so anyone can make the corpus again and
compare.

## The metadata

`croissant.json` follows the [Croissant](https://docs.mlcommons.org/croissant/docs/croissant-spec.html) format and its [Responsible AI](https://docs.mlcommons.org/croissant/docs/croissant-rai-spec.html) extension. Four of its fields say what a user has to know:

* **`rai:dataBiases`**: how much the shape of a report gives away.
* **`rai:dataLimitations`**: the data is made up for research, and no working classifier should be trained on it.
* **`rai:personalSensitiveInformation`**: the labels are invented and describe no real organization or clearance system.
* **`rai:dataCollectionMissingData`**: what each event is sure to contain, and what was corrected.

`pharos.croissant` writes the file, and CI checks it with `mlcroissant`. To run that check
yourself:

```bash
uv sync --group croissant
uv run pytest tests/test_croissant_validation.py
```

## Where a number came from

Every file in `results/` carries a block like this one:

```json
{
  "pharos_version": "0.1.0",
  "git_commit": "1ec0d01a2b3c",
  "git_dirty": false,
  "generated_at": "2026-07-30T19:12:04+00:00",
  "python": "3.13.1",
  "platform": "Linux-6.6.87-x86_64",
  "executable": ".venv/bin/python3",
  "seed": 7,
  "model": "qwen2.5:7b-instruct"
}
```

The first seven keys are always there. `seed` is there when the run had one, and `model`,
`model_key` and `endpoint` only when a model was called. So a result that says it used no
model, and names one here, is not what it says. Some scripts add settings of their own.

A `manifest.json` has no time in it, so that two releases from the same seed have the same
hash.

