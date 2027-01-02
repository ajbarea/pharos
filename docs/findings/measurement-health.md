---
description: Which results may be quoted as evidence that something works, which may not, and why.
---

# Measurement health

Which results may be quoted as evidence that something works, which may not, and why.

`pharos.validity` inspects every measurement for the conditions that make a score
misleading and marks the artifact unquotable when it trips one. That flag used to be
computed, warned about on the console, and then read by nothing, which made it a
console message rather than a property of the record.

It is published here instead of policed. A guard forbidding prose from quoting a
flagged number would be wrong: quoting one as evidence that something *failed* is
exactly what the flag asserts, and is what
[finding 3b](03b-over-escalation.md) correctly
does with six models that do not clear their own majority floor. What the flag forbids
is quoting such a number as evidence of capability.

This table is generated from `results/` and CI fails when it drifts from them.

<!-- BEGIN GENERATED: measurement-health -->
| Artifact | n | Quotable | Why not |
| --- | --- | --- | --- |
| `adapter_learnability` | 60 | **no** | **base**: 9/60 answers were unparsable (15%); every other number describes only the remainder; accuracy 0.392 does not beat the majority floor 0.647: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `analyst_review` | 40 | yes | - |
| `audit_policy` | 2 | **no** | n=2 is below 30; treat differences as provisional |
| `authority_anchors` | 11 | **no** | n=11 is below 30; treat differences as provisional |
| `blind_spot` | 105 | yes | - |
| `channel_bias` | 200 | yes | - |
| `consensus_reliability` | 200 | yes | - |
| `correlated_fleets` | 60 | yes | - |
| `decode_stability` | 30 | yes | - |
| `difficulty_confound` | 200 | yes | - |
| `edge_cost` | 199 | yes | - |
| `error_shape` | 69 | yes | - |
| `fleet_linkage` | 200 | yes | - |
| `label_fidelity` | 40 | yes | - |
| `latent_blindspot` | 200 | yes | - |
| `learnability` | 600 | **no** | **rows[0]**: accuracy 0.482 does not beat the majority floor 0.685: this is not evidence of capability |
| `learnability_replication` | 600 | **no** | **rows[0]**: accuracy 0.507 does not beat the majority floor 0.685: this is not evidence of capability |
| `privacy_budget` | 200 | yes | - |
| `review_adapter-any-one-xseed101` | 600 | **no** | **adapter**: accuracy 0.465 does not beat the majority floor 0.680: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-any-one` | 600 | **no** | **adapter**: accuracy 0.467 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-by-the-book-xseed101` | 600 | **no** | **base**: 75/600 answers were unparsable (12%); every other number describes only the remainder; accuracy 0.347 does not beat the majority floor 0.674: this is not evidence of capability |
| `review_adapter-by-the-book` | 600 | **no** | **base**: 82/600 answers were unparsable (14%); every other number describes only the remainder; accuracy 0.371 does not beat the majority floor 0.680: this is not evidence of capability |
| `review_adapter-inattentive-xseed101` | 600 | yes | - |
| `review_adapter-inattentive` | 600 | yes | - |
| `review_adapter-t1s0.05` | 600 | **no** | **adapter**: accuracy 0.465 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0.1` | 600 | **no** | **adapter**: accuracy 0.467 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0.15` | 600 | **no** | **adapter**: accuracy 0.388 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0.2` | 600 | **no** | **adapter**: accuracy 0.435 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0.3` | 600 | **no** | **adapter**: accuracy 0.310 does not beat the majority floor 0.690: this is not evidence of capability; every prediction was positive: the model is not discriminating, and precision/recall describe the class balance rather than the model; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0.4` | 600 | **no** | **adapter**: accuracy 0.390 does not beat the majority floor 0.690: this is not evidence of capability |
| `review_adapter-t1s0.5` | 600 | **no** | **adapter**: accuracy 0.310 does not beat the majority floor 0.690: this is not evidence of capability; every prediction was positive: the model is not discriminating, and precision/recall describe the class balance rather than the model; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t1s0` | 600 | **no** | **base**: 82/600 answers were unparsable (14%); every other number describes only the remainder; accuracy 0.371 does not beat the majority floor 0.680: this is not evidence of capability |
| `review_adapter-t2s0.05` | 600 | yes | - |
| `review_adapter-t2s0.1` | 600 | yes | - |
| `review_adapter-t2s0.15` | 600 | yes | - |
| `review_adapter-t2s0.2` | 600 | yes | - |
| `review_adapter-t2s0.3` | 600 | **no** | **adapter**: accuracy 0.680 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t2s0.4` | 600 | **no** | **adapter**: accuracy 0.600 does not beat the majority floor 0.690: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `review_adapter-t2s0.5` | 600 | **no** | **adapter**: accuracy 0.328 does not beat the majority floor 0.690: this is not evidence of capability |
| `review_adapter-t2s0` | 600 | yes | - |
| `review_adapter-t3s0.05` | 600 | yes | - |
| `review_adapter-t3s0.1` | 600 | yes | - |
| `review_adapter-t3s0.15` | 600 | yes | - |
| `review_adapter-t3s0.2` | 600 | yes | - |
| `review_adapter-t3s0.3` | 600 | yes | - |
| `review_adapter-t3s0.4` | 600 | **no** | **adapter_vs_teacher**: accuracy 0.548 does not beat the majority floor 0.560: this is not evidence of capability |
| `review_adapter-t3s0.5` | 600 | **no** | **adapter**: accuracy 0.360 does not beat the majority floor 0.690: this is not evidence of capability |
| `review_adapter-t3s0` | 600 | yes | - |
| `review_adapter-two-of-three-xseed101` | 600 | yes | - |
| `review_adapter-two-of-three` | 600 | yes | - |
| `review_sweep` | 40 | yes | - |
| `secure_reliability` | 200 | yes | - |
| `selective_risk` | 140 | yes | - |
| `tagged_aggregation` | 200 | yes | - |
| `triage_lift-llama3.1-8b` | 40 | **no** | accuracy 0.600 does not beat the majority floor 0.650: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `triage_lift-llama3.2-3b` | 40 | yes | - |
| `triage_lift-mistral-7b` | 40 | **no** | accuracy 0.487 does not beat the majority floor 0.641: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `triage_lift-qwen2.5-14b` | 40 | **no** | accuracy 0.625 does not beat the majority floor 0.650: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `triage_lift-qwen2.5-3b` | 40 | yes | - |
| `triage_lift-qwen2.5-7b` | 40 | **no** | accuracy 0.450 does not beat the majority floor 0.650: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |
| `triage_lift` | 40 | **no** | accuracy 0.450 does not beat the majority floor 0.650: this is not evidence of capability; recall is 1.000 while false positives exceed true positives: the model escalates indiscriminately, which scores well on recall alone |

**27 of 61** assessed artifacts are flagged. A flagged number may still be quoted as evidence that something *failed*, which is what the flag asserts; it may not be quoted as evidence of capability.

**Carrying no validity assessment, which is a gap rather than a pass:** `corpus_sensitivity`, `estimator_initialization`, `governance_sensitivity`.

Exempt, because there is no sampling question to answer:

- `adapter_replication`: compares assessed adapter artifacts against their own replicates; the question is whether two runs agree, which no sampling flag answers
- `external_gate_validation`: carries its own permutation-null statistics per corpus
- `federation_eligibility`: deterministic over the label lattice; nothing is sampled
- `fl_benchmarks`: sizes the problem rather than settling it, is quoted nowhere in the manuscript, and reports a bootstrap interval per condition instead of a flag
- `fleet_sensitivity`: a sweep over a nuisance parameter; reports invariants, samples nothing
- `gate_determinism`: reports the gate's surface baseline at full precision on one machine; the result is the comparison against another machine, not the number
- `gate_determinism-cluster`: the second machine of that comparison
- `guard_mutations`: four deterministic edits, each either noticed by the suite or not; there is no population the four are drawn from and no n a flag could be computed against
- `power`: prices hypothetical evaluation sizes; simulates outcomes rather than measuring any
- `teacher_fleet`: aggregates assessed adapter artifacts; adds no measurement of its own
- `triage_lift`: superseded by the per-model triage_lift-* artifacts, which are assessed
<!-- END GENERATED: measurement-health -->
