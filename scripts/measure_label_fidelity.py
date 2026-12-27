#!/usr/bin/env python3
"""Does attribution recover a correct governed label?

This is the experiment the whole design rests on. A ledger entry's label is the
join of the labels of every source that fed the turn, so if attribution is wrong
the label is wrong, and the two error directions are not equally bad:

- Over-attribution inflates the join. The entry is needlessly restricted, which
  costs federation. Safe, and called `creep` here.
- Under-attribution deflates it. The entry looks more releasable than it is, which
  is how restricted material reaches a shared adapter. Called `leak`, and it must
  never happen.

Both names compare two labels. Neither says that restricted text was seen in an output.
An answer that traces to no source, such as a refusal, is measured against every source's
label. It has no recall or precision, so it is counted apart and left out of both means.

Run from the repo root with Ollama serving:

    uv run python scripts/measure_label_fidelity.py --out results/label_fidelity.json
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from pharos.attribute import DEFAULT_ENDPOINT, DEFAULT_MODEL, attribute_leave_one_out
from pharos.detect import detector_accuracy
from pharos.generate import GeneratorConfig, generate
from pharos.models import resolve
from pharos.provenance import run_provenance
from pharos.tasks import build_tasks
from pharos.telemetry import give_up, run_program
from pharos.validity import check_sample_size


def mean_over_traced(rows: list[dict[str, Any]], name: str) -> float | None:
    """The mean of `name` over the answers that trace to a source, or None when none does."""
    values = [float(row[name]) for row in rows if row["truly_contributing"]]
    return round(statistics.mean(values), 4) if values else None


def _shown(value: float | None) -> str:
    return "none, every answer is untraced" if value is None else f"mean {value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # 40, not 8, and not 24. Finding 1 was first taken at n=8 and retracted, and 24
    # was then chosen as "not 8" rather than as "enough" -- below the n=30 floor
    # `check_sample_size` applies, so every run marked its own output unquotable.
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--events", type=int, default=400)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    # Accept a registry key, a raw tag, or anything the backend knows.
    spec = resolve(args.model)
    args.model = spec.tag

    reports = generate(GeneratorConfig(seed=args.seed, n_events=args.events))
    accuracy = detector_accuracy(reports)
    print(f"detector on this corpus: {accuracy.as_dict()}")
    if accuracy.f1 < 0.95:
        return give_up("detector too weak to interpret attribution; aborting")

    tasks = build_tasks(reports, limit=args.tasks)
    print(f"{len(tasks)} tasks, {len(tasks[0].sources)} sources each, model {args.model}\n")

    rows: list[dict[str, Any]] = []
    outcomes: Counter[str] = Counter()
    for task in tasks:
        attribution = attribute_leave_one_out(task, endpoint=args.endpoint, model=args.model)
        outcome = attribution.label_outcome(task)
        outcomes[outcome] += 1

        attributed = attribution.attributed_label(task)
        truth = attribution.true_label(task)
        # Redundancy: how many asserted facts are carried by more than one source.
        redundant = sum(
            1 for f in attribution.asserted_facts if len(task.sources_containing(f)) > 1
        )
        traced = bool(attribution.truly_contributing)
        rows.append(
            {
                "task_id": task.task_id,
                "asserted_facts": len(attribution.asserted_facts),
                "redundant_facts": redundant,
                "truly_contributing": len(attribution.truly_contributing),
                "attributed": len(attribution.attributed_sources),
                "source_recall": round(attribution.source_recall, 4) if traced else None,
                "source_precision": round(attribution.source_precision, 4) if traced else None,
                "true_label": f"{truth.sensitivity.name}[{','.join(sorted(truth.compartments))}]",
                "attributed_label": (
                    f"{attributed.sensitivity.name}[{','.join(sorted(attributed.compartments))}]"
                ),
                "outcome": outcome,
                "calls": attribution.calls,
            }
        )
        print(
            f"{task.task_id}  facts={len(attribution.asserted_facts):>2} "
            f"redundant={redundant:>2}  true_sources={len(attribution.truly_contributing):>2} "
            f"attributed={len(attribution.attributed_sources):>2}  "
            f"recall={f'{attribution.source_recall:.2f}' if traced else '  --'}  "
            f"{rows[-1]['true_label']:>28} -> {rows[-1]['attributed_label']:<28} {outcome.upper()}"
        )

    recall = mean_over_traced(rows, "source_recall")
    precision = mean_over_traced(rows, "source_precision")
    untraced = sum(1 for row in rows if not row["truly_contributing"])
    print("\n" + "=" * 78)
    print(f"tasks                    {len(rows)}")
    print(f"untraced answers: {untraced} (left out of recall and precision)")
    print(f"source recall            {_shown(recall)}")
    print(f"source precision         {_shown(precision)}")
    print(f"total model calls        {sum(int(r['calls']) for r in rows)}")
    print("label outcomes:")
    for name in ("exact", "creep", "leak", "incomparable"):
        count = outcomes[name]
        share = count / max(len(rows), 1)
        print(f"  {name:14} {count:>3}  ({share:.0%})")
    leaks = outcomes["leak"] + outcomes["incomparable"]
    print(
        f"\nLEAK OR INCOMPARABLE     {leaks / max(len(rows), 1):.0%}"
        "   <- a label mismatch, not an observed leak. Any nonzero value means the label "
        "cannot be trusted as built"
    )
    print("=" * 78)

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "provenance": run_provenance(
                        model=args.model, model_key=spec.key, endpoint=args.endpoint, seed=args.seed
                    ),
                    "model": args.model,
                    "seed": args.seed,
                    "detector": accuracy.as_dict(),
                    # Travels with the number instead of living only in the prose.
                    "validity": check_sample_size(len(rows), label="label_fidelity").as_dict(),
                    "rows": rows,
                    "outcomes": dict(outcomes),
                    "untraced_answers": untraced,
                    "source_recall_mean": recall,
                    "source_precision_mean": precision,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_program(main))
