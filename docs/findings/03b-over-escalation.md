---
description: Six models were asked to judge cases without being told the rule. Every one caught all the real cases and raised false alarms on many ordinary ones. On these 40 cases the two smallest models scored highest.
---

# 3b. Over-escalation is universal, and scale does not fix it

Six models were asked to judge cases without being told the rule. Every one caught all the real cases and raised false alarms on many ordinary ones. On these 40 cases the two smallest models scored highest.

`scripts/sweep_models.sh`, `scripts/compare_models.py`

Finding 3 was measured on one model, so its central observation could have been a
fact about `qwen2.5:7b-instruct` rather than about the task. Six models, three
families, 3B to 14B, 40 rule-withheld tasks each:

| Model | Family | Size | Acc | 95% interval | Majority | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen2.5-3b | Qwen | 3B | **0.775** | [0.650, 0.900] | 0.650 | 0.609 | 1.000 | **0.757** |
| llama3.2-3b | Llama | 3B | **0.675** | [0.525, 0.825] | 0.650 | 0.518 | 1.000 | 0.683 |
| qwen2.5-14b | Qwen | 14B | 0.625 | [0.475, 0.775] | 0.650 | 0.483 | 1.000 | 0.651 |
| llama3.1-8b | Llama | 8B | 0.600 | [0.450, 0.750] | 0.650 | 0.467 | 1.000 | 0.636 |
| mistral-7b | Mistral | 7B | 0.487 | [0.325, 0.650] | 0.641 | 0.412 | 1.000 | 0.583 |
| qwen2.5-7b | Qwen | 7.6B | 0.450 | [0.300, 0.600] | 0.650 | 0.389 | 1.000 | 0.560 |

??? danger "Re-measured 2026-08-03 on the corrected corpus, and one claim did not survive"
    Every row above was re-run after the generator defect in
    [5c](05-in-context-learning.md#5c-the-generator-defect-behind-5b-and-the-fix) was fixed. The previous
    version of this table reported that **no model cleared the majority-class floor**,
    and listed that among the three unanimous properties. **Two models now clear it**,
    so that claim is withdrawn as stated. The two that did not survive contact with a
    corrected corpus are the two that were closest to their floor, which is what the
    power table had already said about them.

**Recall is 1.000 everywhere.** Not approximately, exactly, including at 14B. Every
model escalates every significant event and also escalates most routine ones, at
precision between 0.389 and 0.609. The over-escalation reported in finding 3 is a
property of the task under a withheld rule, not an idiosyncrasy of one model. This is
the one claim that has now held across two different corpora.

**Two of six clear the majority-class floor, and three are unresolved.** `qwen2.5-3b`
at 0.775 and `llama3.2-3b` at 0.675 sit above their floor of 0.650, and `qwen2.5-3b`'s
interval clears it outright. For `qwen2.5-14b`, `llama3.1-8b` and `mistral-7b` the
point estimate is below the floor and the interval reaches it, so the supportable
statement is *this sample does not show them clearing it* rather than that they do not.
Only `qwen2.5-7b` is below it with room to spare. A reader comparing any F1 here to 0.5
would still badly overstate what is happening, which is why both floors are reported.

**Scale does not help, and this controls for family.** Within Qwen alone, 3B scores
0.775 and 14B scores 0.625: a 4.7x parameter increase that makes things *worse*, and by
more than it did on the previous corpus. The 14B run needs more than 8 GB of VRAM, which
is the whole reason it is in the sweep.

That is still consistent with finding 5 and still strengthens it. A model that reaches
F1 1.000 when handed the rule is short of neither capability nor parameters. It is
short of the rule, so rule *acquisition* is the whole question.

!!! warning "What this does not claim"
    40 tasks per model, so this is not a ranking. Six of the fifteen pairwise
    comparisons separate at 95% against roughly 0.8 expected by chance, which is more
    than multiplicity explains and still supports only a partial order: nine pairs do
    not separate at all. The table is reported so the unanimity is visible, not to rank
    systems, and the one number to quote from it is recall.

    All six ran at 100% GPU residency for the 3B-8B models; the 14B sat at 64%, checked
    per model rather than assumed.

## These numbers are not bit-reproducible, and the corpus is

Worth stating precisely, because the two halves of this repository behave
differently and the difference is by design.

Re-running the five smaller models on cluster hardware changed **2 of 200
judgements**: `qwen2.5-3b` and `llama3.1-8b` each flipped exactly one task of forty;
the other three were identical. Temperature is 0 and the seed is fixed, so this is
runtime and quantization numerics moving a borderline verdict, not sampling.

The **corpus** reproduces bit-identically across the same two machines: the SHA-256
of the serialized corpus agrees at every seed. The gate's **score** does not, which we
report because `scripts/measure_gate_determinism.py` measured it rather than assuming
it: two of seven seeds disagree, by 1.2e-05 and 6.5e-06, with numpy, scikit-learn,
scipy and the BLAS all at identical versions. The BLAS selects kernels by processor
(AVX-512 on the cluster's Xeon, AVX2 on the laptop's Ryzen) which changes the
reduction order inside the probe fit.

What matters is that no *verdict* moves: the largest disagreement is about four orders
of magnitude below the gap between any measured baseline (0.638--0.660) and the 0.720
acceptance ceiling. That asymmetry is still the reason model calls are confined to
`pharos.attribute`, but the accurate form of it is that the acceptance **decision**
does not drift with the platform, not that the number is identical. The scores measured
*on* the corpus carry roughly a one-percent floor on cross-platform agreement. Quote
model-dependent numbers with the platform named.
