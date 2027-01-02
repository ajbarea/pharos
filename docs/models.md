---
description: Which models Pharos knows, how to name one for a run, and how to compare several on the same tasks.
---

# Choosing a model

Pharos keeps a list of the models it knows. This prints it, and shows which are on your
machine and which have been run on a Pharos task:

```bash
uv run python -m pharos.cli models
```

```text
KEY              TAG                                SIZE    VRAM    INSTALLED  VERIFIED
llama3.2-3b      llama3.2:3b-instruct-q4_K_M        3B      2.3     yes        yes
qwen2.5-3b       qwen2.5:3b-instruct                3B      2.0     yes        yes
qwen2.5-7b       qwen2.5:7b-instruct                7.6B    4.7     yes        yes
llama3.1-8b      llama3.1:8b-instruct-q4_K_M        8B      4.9     yes        yes
mistral-7b       mistral:7b-instruct                7B      4.1     yes        yes
qwen2.5-14b      qwen2.5:14b-instruct               14B     9.0     no         yes
```

## Naming a model

The scripts that call a model through Ollama take `--model` with a key from the list, an Ollama tag, or any other name. `train_adapter.py` takes a Hugging Face model id instead, and `measure_edge_cost.py` takes raw tags only:

```bash
# A key from the list
uv run python scripts/measure_triage_lift.py --model llama3.1-8b --tasks 40

# A model that is not on the list
uv run python scripts/measure_triage_lift.py --model some-model:70b
```

## What the columns mean

| Column | Meaning |
| :--- | :--- |
| `VERIFIED` | `yes` when the model has run the triage task here and its answers could be read. A test checks this, so nobody can set it from a guess |
| `INSTALLED` | Asked of your Ollama each time. It says `no` when Ollama is stopped or the model is elsewhere |

A model that is not on the list still runs. It is recorded with `family: unknown` and
`verified: false`, because the list keeps a history and blocks nothing.

## Models that do not fit

`qwen2.5-14b` needs about 9 GB of graphics memory, which is more than an 8 GB card has. It
was run [on a cluster](cluster.md), so the list above shows it as verified and not
installed.

## Comparing models

```bash
# 40 tasks for each installed model
scripts/sweep_models.sh 40

# Put the results side by side
uv run python scripts/compare_models.py
```

!!! warning "A second model can push the first off the graphics card"
    Ollama decides once, when it loads a model, how much of it goes on the card. Load a
    second model while the first is still there and most of it may run on the processor,
    up to eight times slower, with no warning. `sweep_models.sh` stops each model before
    the next and prints the share that was on the card. On an 8 GB card the 3B to 8B
    models are at 100% and `qwen2.5-14b` is at 64%. Read that number before you trust a
    time.

