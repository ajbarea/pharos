#!/usr/bin/env python3
"""Whether findings 20 to 23 and 28 survive the corpus draw nobody chose on principle.

`measure_governance_sensitivity.py` swept the fleet size and found the compositions were
hard-coded. Finding 24 then swept the corpus draw on the crossing scan alone and found
that its own headline was a single-draw artifact: the committed seed is favourable at
fleets of fifteen and twenty-five, and the crossing that looked like a fixed share is a
distribution spanning 0.520 to 0.600.

That leaves the obvious exposure. Findings 20 through 23 are measured by four scripts
that each hard-coded `SEED = 7` and did not accept a seed at all, so the corpus was not a
sweepable dimension of this project's headline governance results. This sweeps all four:
`measure_audit_policy`, `measure_blind_spot`, `measure_channel_bias` and
`measure_authority_anchors`. `measure_selective_risk` joined them when finding 28 was
measured, before any of its numbers were written down rather than after --- which is the
order this file exists to make normal.

Finding 19's anchor prices were the last cell of that. They are a median over 21 *anchor*
draws inside one corpus, which is an inner multiverse that says nothing about the corpus
the anchors are drawn from -- and the outer one moves them.

Three things the first run found before it measured a policy, all of the same kind as the
fleet defect and all invisible from the committed artifact:

- The **auditable pool is not a constant.** `measure_audit_policy` documents "only 97 of
  200 tasks" as though it were a property of the design; over eight draws it ranges 83 to
  99. Its budget ladder topped out at a hard-coded 95, so the script exited non-zero on
  four of eight draws rather than reporting anything. The ladder is truncated to the pool
  now, and both forms are published.
- **Finding 21's experiment is not constructible on every corpus.** It needs a blind
  channel orthogonal to item difficulty, and refuses to run when the two are entangled.
  At some draws they are. That refusal is correct and is recorded here as data rather
  than treated as a failure -- a draw where the negative control cannot be built is a
  draw that says nothing about the finding, which is different from one that contradicts
  it.
- Every rate below therefore carries its own denominator: draws where the experiment
  could be built, not draws attempted.

Needs no model and no network. Slow: a fresh EM fit per policy per composition per
budget, per draw, plus a permutation test.

    uv run python scripts/measure_corpus_sensitivity.py --out results/corpus_sensitivity.json
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from pharos.governance import ALPHA, DEPLOYABLE, REFUSED_EXIT
from pharos.governance import PERMUTATIONS as _PERMUTATIONS
from pharos.provenance import run_provenance
from pharos.telemetry import get_logger, progress, record, run_program

LOG = get_logger()

#: The draws swept, matching `measure_governance_sensitivity.DRAWS` so the fleet
#: multiverse and the corpus multiverse can be read against each other. 7 is the
#: committed seed and is included rather than held out: the point is to see where it
#: sits in the distribution, and a sweep that excluded it could not say.
DRAWS = (1, 7, 11, 23, 101, 202, 303, 404)

#: Fleet size. Nine only, deliberately. This sweep varies the corpus and holds the fleet
#: at the size every published governance number was measured at; the fleet dimension is
#: `measure_governance_sensitivity.py`'s. Crossing the two would be 32 cells of several
#: minutes each and would confound which dimension moved a result.
FLEET = 9

#: Permutations for the channel detector. Imported rather than restated, for the reason
#: `measure_governance_sensitivity` gives: a p-value floors at 1/(m+1), and a sweep that
#: reduced it would test a weaker instrument than the finding it is checking. Written as
#: its own `= 4200` beside an import of `REFUSED_EXIT` from the same package, which is
#: the drift in miniature: one constant taken from the source and the next copied.
PERMUTATIONS = _PERMUTATIONS

#: What this sweep varies and what it holds fixed, declared in the artifact rather than
#: left to be read off the code.
#:
#: The multiverse is itself a researcher degree of freedom: a sweep that picks its
#: dimensions after seeing which ones are kind to the result is not a robustness check.
#: Each pin below is owned by another sweep or by the finding being tested, so the two
#: are readable against each other instead of being confounded in one grid.
MULTIVERSE = {
    "swept": {"corpus_seed": list(DRAWS)},
    "pinned": {
        "fleet": {
            "value": FLEET,
            "why": "the size every published governance number was measured at; the fleet "
            "dimension belongs to measure_governance_sensitivity.py, and crossing the two "
            "would confound which one moved a result",
        },
        "permutations": {
            "value": PERMUTATIONS,
            "why": "a p-value floors at 1/(m+1), so reducing it would test a weaker "
            "instrument than the finding it checks",
        },
        "anchor_draws": {
            "value": 21,
            "why": "the inner multiverse measure_authority_anchors already reports a median "
            "and range over; this sweep varies the corpus those anchors are drawn from",
        },
    },
}

#: Invariants published as false. Named so the alarm below can fire on a *change* rather
#: than on the standing retractions, and so a retraction quietly reversing itself is
#: itself an event.
KNOWN_FALSE = frozenset(
    {
        "selection_ties_the_oracle_bound_in_every_draw",
        "selection_beats_uniform_in_every_draw",
        "provenance_ties_the_oracle_bound_in_every_draw",
        "provenance_finds_every_corrupted_item_in_every_draw",
        "the_shape_index_picks_the_winning_rule_in_every_draw",
        "the_shape_index_price_is_a_constant",
        "the_auditable_pool_is_a_constant",
        "the_anchor_price_is_a_constant",
    }
)


def run_at(script: str, seed: int, extra: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """One measurement script at one corpus draw, or None if it refused to run.

    A refusal is not a failure here. `measure_blind_spot.py` exits non-zero when the
    channel it needs is entangled with item difficulty, which is a precondition of
    finding 21's design rather than a bug, and a draw that cannot host the experiment
    must be excluded from the denominator rather than counted against the finding.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(Path(__file__).parent / script),
                "--seed",
                str(seed),
                "--out",
                str(out),
                *extra,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        reason = (
            result.stderr.strip().splitlines()[-1][:200] if result.stderr.strip() else "no stderr"
        )
        if result.returncode == REFUSED_EXIT:
            LOG.warning(
                "corpus_sensitivity.draw_refused",
                extra={
                    "event": "corpus_sensitivity.draw_refused",
                    "script": script,
                    "seed": seed,
                    "reason": reason,
                },
            )
            return None
        if result.returncode != 0 or not out.exists():
            # Anything other than the declared refusal is a bug, and swallowing it would
            # shrink the denominator instead of failing: the budget-ladder crash this
            # sweep fixed would have logged four of eight draws as "refused by design".
            raise RuntimeError(f"{script} at seed {seed} exited {result.returncode}: {reason}")
        return json.loads(out.read_text(encoding="utf-8"))


def _better(policy: int | None, baseline: int | None) -> bool:
    """Whether `policy` repairs at a smaller budget. None means never repaired."""
    if policy is None:
        return False
    return baseline is None or policy < baseline


def audit_row(seed: int) -> dict[str, Any] | None:
    """Findings 19 and 20 at one draw: the price, the bound, and the pool."""
    payload = run_at("measure_audit_policy.py", seed)
    if payload is None:
        return None
    thresholds = payload["thresholds"]
    # Whether the fleet was broken at all before a single item was audited, read off the
    # artifact's own budget-zero oracle row exactly as measure_governance_sensitivity
    # does. Deriving it instead from "neither policy repaired" conflates a corpus with
    # nothing to fix and a policy that failed to fix it, which are opposite results.
    unbroken = {
        row["n_wrong"]
        for row in payload["grid"]
        if row["budget"] == 0 and row["policy"] == "oracle" and row["remaining_errors"] == 0
    }
    cells = []
    for composition in payload["compositions"]:
        key = str(composition)
        margin = thresholds["margin"].get(key)
        oracle = thresholds["oracle"].get(key)
        uniform = thresholds["uniform"].get(key)
        cells.append(
            {
                "n_wrong": composition,
                "margin": margin,
                "uniform_median": uniform,
                "oracle": oracle,
                "margin_beats_uniform": _better(margin, uniform),
                #: A tie needs two finite thresholds. `None == None` is two failures to
                #: repair, and counting it as "ties the bound" published a tie at seed
                #: 202, seven wrong, where neither policy reached a repair at any budget.
                "margin_ties_oracle": margin is not None and margin == oracle,
                #: Nothing to repair, taken from the corpus rather than from the policies
                #: failing on it. "No policy helps here" and "this policy lost" are
                #: different results and only the second is about selection.
                "nothing_repaired": composition in unbroken,
            }
        )
    return {
        "seed": seed,
        "auditable_pool": payload["auditable_pool"],
        "budgets": payload["budgets"],
        "budgets_requested": payload.get("budgets_requested", payload["budgets"]),
        "ladder_truncated": len(payload["budgets"])
        < len(payload.get("budgets_requested", payload["budgets"])),
        "best_deployable": payload["best_deployable"],
        "cells": cells,
    }


def blind_row(seed: int) -> dict[str, Any] | None:
    """Findings 21 and 23 at one draw, or None where the channel is not constructible."""
    payload = run_at("measure_blind_spot.py", seed)
    if payload is None:
        return None
    unanimous = str(payload["fleet"])
    rates = payload["audit_hit_rate"][unanimous]
    # From the shared policy list, not from a key the blind-spot artifact never had.
    # `payload.get("deployable", ())` was always empty, so `all()` over it was vacuously
    # true and finding 21's headline row asserted a comparison that never ran.
    deployable = [p for p in DEPLOYABLE if p in rates]
    if not deployable:
        raise RuntimeError(
            f"seed {seed}: none of {DEPLOYABLE} appear in the blind-spot hit rates, so "
            "finding 21's claim cannot be evaluated on this draw"
        )
    at_budget = {
        row["policy"]: row
        for row in payload["grid"]
        if row["n_blind"] == payload["fleet"] and row["budget"] == 20
    }
    return {
        "seed": seed,
        "disagreement_policies_at_chance": all(rates[p] <= 0.25 for p in deployable),
        #: Every policy's rate, so the prose comparison can be checked against the
        #: artifact rather than taken on trust.
        "hit_rate_at_unanimity": rates,
        "policies_read": deployable,
        "oracle_finds_all": rates.get("oracle") == 1.0,
        "channel_ties_oracle": (
            rates.get("channel") is not None and rates.get("channel") == rates.get("oracle")
        ),
        "channel_hit_rate": rates.get("channel"),
        "channel_corrected": at_budget.get("channel", {}).get("corrected"),
        "oracle_corrected": at_budget.get("oracle", {}).get("corrected"),
    }


def anchor_row(seed: int) -> dict[str, Any] | None:
    """Finding 19 at one draw: what an authority of record costs, per composition.

    The script already sweeps 21 *anchor* draws inside one corpus and reports a median
    with its range, because a single anchor draw is not a price. This sweeps the corpus
    the anchors are drawn from, which is the outer multiverse that sweep does not cover.
    """
    payload = run_at("measure_authority_anchors.py", seed)
    if payload is None:
        return None
    return {
        "seed": seed,
        "compositions": {
            key: {
                "reached": entry["reached"],
                "seeds": entry["seeds"],
                "median": entry["median"],
                "lowest": entry["lowest"],
                "highest": entry["highest"],
            }
            for key, entry in payload["anchors_needed_spread"].items()
        },
    }


def selective_row(seed: int) -> dict[str, Any] | None:
    """Finding 28 at one draw: what abstention buys once the audit budget buys nothing.

    Read only in the regimes where the shared blind spot is the whole of the estimator's
    error --- the artifact computes that set itself, from the healthy fleet's own error
    count --- because the slip rate that breaks a healthy fleet is a control for a
    different claim and no rule aimed at a shared standard can move a column dominated by
    random noise.
    """
    payload = run_at("measure_selective_risk.py", seed)
    if payload is None:
        return None
    findings = payload["findings"]
    unanimous = max(payload["shares"])
    shared = payload["shared_only_slip_rates"]
    at_unanimity = [
        f for f in payload["fleets"] if f["n_blind"] == unanimous and f["slip_rate"] in shared
    ]
    # The bound, per regime: does withholding by provenance remove as much as withholding
    # the wrong labels themselves would. `None == None` is two policies failing rather than
    # a tie, which is the defect an independent review caught in `audit_row`.
    ties = [
        f["policies"]["channel"]["halved_at"] is not None
        and f["policies"]["channel"]["halved_at"] == f["policies"]["oracle"]["halved_at"]
        for f in at_unanimity
    ]
    return {
        "seed": seed,
        "shared_only_slip_rates": shared,
        "random_error_control": payload["random_error_control"],
        "confidence_fails_at_unanimity": not findings["confidence_abstention_works_at_unanimity"],
        "consensus_fails_at_unanimity": not findings["consensus_abstention_works_at_unanimity"],
        "provenance_works_at_unanimity": findings["provenance_abstention_works_at_unanimity"],
        "confidence_works_on_random_error": findings["confidence_abstention_works_on_random_error"],
        "provenance_ties_the_bound_at_unanimity": bool(ties) and all(ties),
        "coverage_cost_at_unanimity": [
            next(
                (
                    c["coverage"]
                    for c in payload["grid"]
                    if c["n_blind"] == unanimous
                    and c["slip_rate"] == f["slip_rate"]
                    and c["policy"] == "channel"
                    and c["withheld"] == f["policies"]["channel"]["halved_at"]
                ),
                None,
            )
            for f in at_unanimity
        ],
        "false_detection_coverage": [e["coverage_at_20"] for e in payload["false_detection"]],
    }


def error_shape_row(seed: int) -> dict[str, Any] | None:
    """Finding 29 at one draw: is the shape of the error visible, and is it actionable?

    Two questions rather than one, because they came apart. The index tracking the shared
    share is a claim about the statistic; picking the rule that wins is a claim about
    what a deployment should do with it, and the second can fail while the first holds.
    """
    payload = run_at("measure_error_shape.py", seed)
    if payload is None:
        return None
    findings = payload["findings"]
    decidable = payload["decidable_cells"]
    correct = payload["correct_predictions"]
    return {
        "seed": seed,
        "calibrated_on_a_healthy_fleet": findings["index_is_calibrated_on_a_healthy_fleet"],
        "rises_with_the_shared_share": findings["index_rises_with_the_shared_share"],
        "picks_the_winning_rule_everywhere": findings["the_index_picks_the_rule_that_wins"],
        "silent_fleet_reports_undiagnosable": findings["a_silent_fleet_reports_undiagnosable"],
        "decidable_cells": decidable,
        "correct_predictions": correct,
        #: The number the accuracy rate does not carry. A predictor wrong in a cell where
        #: both rules are within a task of each other has cost almost nothing, and this
        #: work has already published one rate that read as worse than it was.
        "worst_cost_of_a_wrong_call": payload["worst_cost_of_a_wrong_call"],
    }


def channel_row(seed: int) -> dict[str, Any] | None:
    """Finding 22 at one draw: is the blinded channel detected, controls still silent?"""
    payload = run_at("measure_channel_bias.py", seed, ("--permutations", str(PERMUTATIONS)))
    if payload is None:
        return None
    blind_channel = payload["blind_channel"]
    unanimous = max(payload["shares"])
    at_unanimity = [c for c in payload["sweep"] if c["n_blind"] == unanimous]
    blinded = [d for c in at_unanimity for d in c["detections"] if d["channel"] == blind_channel]
    others = [d for c in at_unanimity for d in c["detections"] if d["channel"] != blind_channel]
    return {
        "seed": seed,
        "blinded_detected_at_every_noise_level": bool(blinded)
        and all(d["detected"] for d in blinded),
        "no_other_channel_detected": not any(d["detected"] for d in others),
        "controls_clean": payload["controls_clean"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, nargs="+", default=list(DRAWS))
    parser.add_argument("--skip-channel", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    floor = 1.0 / (PERMUTATIONS + 1)
    if floor >= ALPHA:
        raise SystemExit(
            f"{PERMUTATIONS} permutations floor the p-value at {floor:.5f}, at or above "
            f"alpha {ALPHA}; finding 22 would read as moved when nothing had moved"
        )

    audit, blind, channel, anchors, selective, shape = [], [], [], [], [], []
    for seed in args.draws:
        progress("corpus_sensitivity.draw", seed=seed)
        print(f">>> draw {seed}")
        if (row := audit_row(seed)) is not None:
            audit.append(row)
        if (row := blind_row(seed)) is not None:
            blind.append(row)
        if (row := anchor_row(seed)) is not None:
            anchors.append(row)
        if (row := selective_row(seed)) is not None:
            selective.append(row)
        if (row := error_shape_row(seed)) is not None:
            shape.append(row)
        if not args.skip_channel and (row := channel_row(seed)) is not None:
            channel.append(row)

    # Cells where a repair was needed at all. A composition nothing repairs prices no
    # policy, and scoring it would mark selection down for failing a fleet no budget
    # in the ladder reaches.
    priced = [cell for row in audit for cell in row["cells"] if not cell["nothing_repaired"]]
    ties = [c for c in priced if c["margin_ties_oracle"]]
    beats = [c for c in priced if c["margin_beats_uniform"]]

    pools = sorted(row["auditable_pool"] for row in audit)
    for row in audit:
        record("corpus_sensitivity.auditable_pool", row["auditable_pool"], seed=row["seed"])

    by_composition = {}
    for cell in priced:
        entry = by_composition.setdefault(
            cell["n_wrong"], {"n_wrong": cell["n_wrong"], "draws": 0, "beats": 0, "ties": 0}
        )
        entry["draws"] += 1
        entry["beats"] += bool(cell["margin_beats_uniform"])
        entry["ties"] += bool(cell["margin_ties_oracle"])

    payload = {
        "fleet": FLEET,
        "draws": args.draws,
        "permutations": PERMUTATIONS,
        "multiverse": MULTIVERSE,
        "audit": audit,
        "blind": blind,
        "channel": channel,
        "anchors": anchors,
        "selective": selective,
        "error_shape": shape,
        "auditable_pool_range": [pools[0], pools[-1]] if pools else None,
        "by_composition": sorted(by_composition.values(), key=lambda e: e["n_wrong"]),
        "draws_attempted": len(args.draws),
        "draws_hosting_the_blind_spot": len(blind),
        "draws_hosting_selective_abstention": len(selective),
        "draws_hosting_the_shape_test": len(shape),
        "invariants": {
            #: Finding 20's deep claim, and the one that makes it a bound rather than a
            #: lucky draw. If selection ties the oracle everywhere, no better selection
            #: rule exists on this signal.
            "selection_ties_the_oracle_bound_in_every_draw": len(ties) == len(priced),
            #: Finding 20's headline. Weaker than the bound, and the one that moves.
            "selection_beats_uniform_in_every_draw": len(beats) == len(priced),
            #: Findings 21 and 23, on the draws where the experiment is constructible.
            "disagreement_collapses_at_unanimity_wherever_measurable": bool(blind)
            and all(r["disagreement_policies_at_chance"] for r in blind),
            #: Finding 23, split into the two claims it was making at once. Selecting on
            #: the channel the detector named ties the best any selection rule could do,
            #: which is the result; that the bound happens to sit at 1.00 is a property
            #: of the committed corpus, and at other draws the oracle itself finds only
            #: three quarters. Reporting them together read the second as the first.
            "provenance_ties_the_oracle_bound_in_every_draw": bool(blind)
            and all(r["channel_ties_oracle"] for r in blind),
            "provenance_finds_every_corrupted_item_in_every_draw": bool(blind)
            and all(r["channel_hit_rate"] == 1.0 for r in blind),
            "no_policy_repairs_an_unanchored_label": bool(blind)
            and all(r["channel_corrected"] == 0 and r["oracle_corrected"] == 0 for r in blind),
            #: Finding 19's load-bearing negative, and the one quoted outside this repo:
            #: an authority of record buys nothing at unanimity, at any budget the ladder
            #: reaches. If this ever came back true on some draw, the twelve-month
            #: deliverable would change shape.
            "nothing_repairs_unanimity_in_any_draw": bool(anchors)
            and all(r["compositions"]["9"]["reached"] == 0 for r in anchors),
            #: Finding 19's prices. Published as single numbers -- 12 at a bare majority,
            #: 80 at six, 150 at seven -- from one corpus.
            "the_anchor_price_is_a_constant": bool(anchors)
            and all(
                len({r["compositions"][key]["median"] for r in anchors}) == 1
                for key in ("5", "6", "7")
            ),
            #: Finding 28, in the four claims it makes. The first two are the failure the
            #: finding is about and are expected to hold everywhere: a rule reading
            #: confidence, and its textbook inversion, are both blind to a wrong standard
            #: nobody dissents from. The third is the deployable action. The fourth is the
            #: bound, and it is the one finding 26 would predict moves: `channel` ties the
            #: oracle on a corpus whose difficulty structure is discrete and known, and on
            #: two of eight draws finding 26 already found that tie failing.
            "confidence_abstention_fails_at_unanimity_in_every_draw": bool(selective)
            and all(r["confidence_fails_at_unanimity"] for r in selective),
            "consensus_abstention_fails_at_unanimity_in_every_draw": bool(selective)
            and all(r["consensus_fails_at_unanimity"] for r in selective),
            "provenance_abstention_works_at_unanimity_in_every_draw": bool(selective)
            and all(r["provenance_works_at_unanimity"] for r in selective),
            "provenance_abstention_ties_the_bound_in_every_draw": bool(selective)
            and all(r["provenance_ties_the_bound_at_unanimity"] for r in selective),
            #: The control that makes the two failures above statements about the shape of
            #: the error rather than about abstention. A draw where no swept slip rate
            #: breaks a healthy fleet reports None and is excluded rather than counted.
            "confidence_abstention_works_on_random_error_wherever_measurable": bool(selective)
            and all(
                r["confidence_works_on_random_error"]
                for r in selective
                if r["confidence_works_on_random_error"] is not None
            ),
            #: Finding 29, in the three claims it separates. The first two are about the
            #: statistic and are expected to hold; the third is about acting on it and is
            #: published as false on the committed corpus, because the index gets two
            #: near-tie cells wrong. Registering all three is what makes a change in any
            #: of them visible.
            "the_shape_index_is_calibrated_in_every_draw": bool(shape)
            and all(r["calibrated_on_a_healthy_fleet"] for r in shape),
            "the_shape_index_tracks_the_shared_share_in_every_draw": bool(shape)
            and all(r["rises_with_the_shared_share"] for r in shape),
            "the_shape_index_picks_the_winning_rule_in_every_draw": bool(shape)
            and all(r["picks_the_winning_rule_everywhere"] for r in shape),
            #: Finding 29's price, and the reason this invariant exists at all. The
            #: committed corpus's worst wrong call cost 0.011 of published error rate,
            #: and that number reached a findings page, a manuscript abstract, a
            #: contribution list and a conclusion before this sweep ran. Across draws it
            #: ranges to 0.05. Same shape as finding 19's anchor prices, caught one step
            #: earlier.
            "the_shape_index_price_is_a_constant": bool(shape)
            and len(
                {
                    r["worst_cost_of_a_wrong_call"]
                    for r in shape
                    if r["worst_cost_of_a_wrong_call"] is not None
                }
            )
            <= 1,
            #: Finding 22.
            "blinded_channel_detected_and_controls_silent": (
                bool(channel)
                and all(
                    r["blinded_detected_at_every_noise_level"] and r["no_other_channel_detected"]
                    for r in channel
                )
            )
            if channel
            else None,
            #: The pool the audit budget is a fraction of. Documented as "97 of 200" in
            #: the script that measures it; carried here as an invariant so the next
            #: reader sees a range instead.
            "the_auditable_pool_is_a_constant": bool(pools) and pools[0] == pools[-1],
        },
        "provenance": run_provenance(draws=args.draws, fleet=FLEET, permutations=PERMUTATIONS),
    }

    print()
    print(f"  auditable pool over {len(audit)} draws: {pools[0]} to {pools[-1]}" if pools else "")
    print(f"  blind-spot experiment constructible in {len(blind)}/{len(args.draws)} draws")
    print(f"  abstention experiment constructible in {len(selective)}/{len(args.draws)} draws")
    print(f"  shape test constructible in {len(shape)}/{len(args.draws)} draws")
    print()
    print(f"    {'wrong':>6}{'draws':>7}{'beats uniform':>15}{'ties oracle':>13}")
    print("    " + "-" * 41)
    for entry in payload["by_composition"]:
        print(
            f"    {entry['n_wrong']:>6}{entry['draws']:>7}"
            f"{entry['beats']:>10}/{entry['draws']:<4}{entry['ties']:>8}/{entry['draws']:<4}"
        )
    print()
    for name, value in payload["invariants"].items():
        print(f"{name:<62} {value}")

    # Only invariants that were expected to hold. Three of these are published as false
    # and asserted false by the test suite, so warning on every false one meant the alarm
    # fired identically on every run and a new regression would have been indistinguishable
    # from the standing noise.
    moved = sorted(
        name
        for name, value in payload["invariants"].items()
        if value is False and name not in KNOWN_FALSE
    )
    if moved:
        LOG.warning(
            "corpus_sensitivity.finding_moved",
            extra={"event": "corpus_sensitivity.finding_moved", "moved": moved},
        )
    restored = sorted(n for n in KNOWN_FALSE if payload["invariants"].get(n) is True)
    if restored:
        LOG.warning(
            "corpus_sensitivity.retraction_reversed",
            extra={"event": "corpus_sensitivity.retraction_reversed", "restored": restored},
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_program(main))
