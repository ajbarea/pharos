---
description: The agent fits on an ordinary 8 GB graphics card. A round of sharing would send one small file, because only the added weights move and the base model stays put. Its size is worked out from the weights, not measured on a network.
---

# 14. What the agent costs on the hardware it is meant to run on

The agent fits on an ordinary 8 GB graphics card. A round of sharing would send one small file, because only the added weights move and the base model stays put. Its size is worked out from the weights, not measured on a network.

`scripts/measure_edge_cost.py`, `results/edge_cost.json`

Findings 1 to 13 ask whether the triage agent is *correct*. None of them asks whether it
fits. The application is edge triage on nodes "operating on the scale of a laptop",
and a correct agent that does not fit is not a result.

The gap turned out to be half-closed already and never reported. Findings 1 to 3 and 5
were all measured on an 8 GB consumer GPU, which is laptop-class hardware, so those
accuracy numbers were edge numbers the whole time. What was missing was a cost attached
to them.

Three costs, because they bind at different moments.

| Cost | Measured | What it governs |
| --- | --- | --- |
| **Sync**, per node per round | **57.1 MiB** (bf16) | Bandwidth to personalize |
| **Footprint**, resident | 4,466 MiB (7B) / 1,841 MiB (3B) | Whether the node can answer at all |
| **Cold start** | **3.7 s** | Waking a node that slept |
| **Warm decision** | **0.321 s** median, 0.337 s p95 (n=199) | Throughput once resident |

**A round costs the adapter, not the model.** The adapter is 29,933,568 of
3,115,872,256 parameters, 0.961%, so a personalization round puts **57.1 MiB** on the
wire at bf16 and the base never moves. Doubling that to 114 MiB is the cost of saving
a checkpoint in fp32 without noticing, which is worth stating because it is invisible
until someone measures the file.

**One resident node sustains about 11,200 triage decisions per hour** at 0.321 s
median. Waking a node costs 3.7 s, or what **11 warm decisions** cost, which is the
number that matters for a duty cycle: a node that sleeps between watches pays it every
time, and one held resident pays it once.

!!! warning "The cold start is forced, and it has to be"
    An earlier run of this measurement reported a 0.6 s cold start and labelled it
    "the weights reaching VRAM". They had never left: the server keeps a model resident
    for minutes after a request, so the figure silently depended on whether anything
    had touched the model recently. The script now evicts the model before timing, so
    the label is true by construction rather than by luck. Run twice back to back it
    reports 4.2 s and 3.6 s where the unforced version reported 0.6 s.

    This is [finding 9](09-repeated-prompts.md)
    wearing different clothes. There a repeated prompt measured a warm cache and was
    reported as irreproducibility; here a repeated *run* measured a warm model and was
    nearly reported as a cold start. Both come from the same place: a first call is not
    like the calls after it, and a measurement that does not say which kind it took is
    not saying what it measured.

!!! note "What this does not settle"
    One machine, one server, one quantization, `num_predict` of 8 because a triage
    answer is one word. The spread is tight (0.297 s to 0.337 s) but tightness on one
    machine is not generality.

    This was measured at nineteen warm calls until 2026-08-04 and marked unquotable for
    it. That was the smaller problem. At nineteen the reported p95 was
    `warm[min(n-1, int(0.95*n))]`, which is `warm[18]`: **the largest value in the
    sample**, published under a percentile's name, and the maximum of nineteen draws is
    the noisiest statistic they admit. At 199 the same index is the tenth largest, which
    is an estimate. The corpus had to grow too: `--tasks 200` was silently capped at 59
    because only 60 events were generated, so the requested sample was really the corpus
    size. Nothing
    here measures energy or thermal throttling, which current on-device guidance treats
    as the binding constraint on sustained mobile inference and which an 8 GB desktop
    card will not reproduce. The sync figure is arithmetic on parameter counts rather
    than a file on a wire, so it omits protocol overhead and any compression.
