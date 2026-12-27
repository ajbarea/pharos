"""Provenance-gated gradient router: which adapter a decision record trains.

Determines whether an analyst's decision record trains:
1. Personal Adapter (Style, Need-to-Know, Personal Priorities) - STAYS LOCAL ON NODE
2. Shared Adapter (Tradecraft, Tool Patterns, Failure Avoidance) - FEDERATES TO FLEET

Nothing reaches the shared adapter unless `pharos.disclosure` would release it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pharos.disclosure import (
    DEFAULT_RELEASE_POLICY,
    Disposition,
    Purpose,
    Reason,
    ReleasePolicy,
    admit,
)
from pharos.fleet import FLEET_CEILING
from pharos.telemetry import record_routine, span

if TYPE_CHECKING:
    from pharos.labels import Label
    from pharos.ledger.record import DecisionRecord


class RoutingTarget(StrEnum):
    PERSONAL_ONLY = "personal_only"
    SHARED_FEDERATED = "shared_federated"
    BOTH = "both"
    DISCARD = "discard"


@dataclass(frozen=True)
class RoutingVerdict:
    """Outcome of routing a decision record to LoRA adapters."""

    target: RoutingTarget
    reason: str
    is_personal_classified: bool
    is_tradecraft_pattern: bool


class ProvenanceRouter:
    """Enforces data provenance boundaries before gradient calculation.

    A correction reaches the shared adapter only when the release gate would release, at
    `ceiling` and with nobody to ask, the label the record would leave under. A label that
    needs an approval stays personal, like one that may never leave.

    A ban on a source holds whatever a reviewer corrects: a record stays personal when its
    proposed or corrected label names a compartment `policy` bans from fleet training, or
    when the gate or the reviewer found such a ban. A record holds labels and not its
    sources, so a source both labels leave out cannot be seen here.

    The decision already on the record can only hold it back further. A record also stays
    personal, whatever its corrected label, when it was proposed at RESTRICTED or under a
    label that cannot be read, when the objection was a compartment, or when the gate
    judged this same label and did not release it.

    `ceiling` defaults to the one the shared adapter is released under in every fleet
    measurement, `OPEN[]`. It is stricter than `pharos.analyst.DEFAULT_CEILING`, the
    `INTERNAL[SENSOR]` aggregator a reviewer releases to, so a correction a reviewer was
    satisfied with, such as `OPEN[SENSOR]`, can still stay personal.
    """

    def __init__(
        self, *, ceiling: Label = FLEET_CEILING, policy: ReleasePolicy = DEFAULT_RELEASE_POLICY
    ) -> None:
        self._ceiling = ceiling
        self._policy = policy

    def route(self, record_data: DecisionRecord) -> RoutingVerdict:
        with span("ledger.route", record_id=record_data.record_id, task_id=record_data.task_id):
            verdict = self._evaluate_routing(record_data)
            # Routine, not headline: a caller routes every record it holds, so at INFO
            # this is one line per decision and it buries whatever the caller was
            # actually reporting. The end-to-end smoke test emitted ten of these above
            # its own five lines of output. The routing of a *single* record is still
            # visible with `PHAROS_LOG_LEVEL=DEBUG`, and the span above carries the
            # record and task ids either way.
            record_routine(
                "ledger.routing", 1, routed_to=verdict.target.value, analyst=record_data.analyst_id
            )
            return verdict

    def _evaluate_routing(self, record: DecisionRecord) -> RoutingVerdict:
        # 1. Check for unparsed or rejected calls without revision
        if record.action == "reject" and record.corrected_verdict is None:
            return RoutingVerdict(
                target=RoutingTarget.DISCARD,
                reason="Bare rejection carries no supervision payload for training",
                is_personal_classified=False,
                is_tradecraft_pattern=False,
            )

        # 2. Check if decision involves RESTRICTED or specific compartment grounds
        is_restricted = "RESTRICTED" in record.proposed_release or (
            record.corrected_release and "RESTRICTED" in record.corrected_release
        )
        has_compartment_reason = Reason.COMPARTMENT_NOT_HELD in record.reasons

        if is_restricted or has_compartment_reason:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="Carries RESTRICTED sensitivity or compartment need-to-know; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 3. An unreadable proposal: neither a ban nor the level can be checked on it
        proposed = record.proposed_label()
        if proposed is None:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="The proposed label cannot be read; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 4. A use the owner ruled out, found by the gate, the reviewer or this router's own
        # policy. Asked of the proposal: a correction can drop the compartment from the
        # label, and what was learned from the source is still in the record.
        if (
            Reason.PURPOSE_PROHIBITED in (record.proposal_reason, *record.reasons)
            or self._policy.prohibits(proposed, Purpose.FLEET_TRAINING) is not None
        ):
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="Its owner prohibits this use; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 5. The gate's recorded answer, when no correction changed the label it judged
        release = record.final_release()
        if release == proposed and record.proposal_disposition != Disposition.RELEASE:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="The release gate did not release this label; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 6. Ask the release gate about the label this record would leave under
        if release is None or not admit(release, self._ceiling, self._policy).may_release:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="The release gate does not clear this record's label; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 7. Check for general tradecraft failure avoidance
        is_tradecraft = record.action in ("accept", "revise") and (
            "verdict" in record.grounds or "release" in record.grounds
        )

        if is_tradecraft:
            return RoutingVerdict(
                target=RoutingTarget.SHARED_FEDERATED,
                reason="General tradecraft pattern; cleared for federated shared adapter",
                is_personal_classified=False,
                is_tradecraft_pattern=True,
            )

        return RoutingVerdict(
            target=RoutingTarget.PERSONAL_ONLY,
            reason="Defaulting to local personal adapter for unclassified feedback",
            is_personal_classified=True,
            is_tradecraft_pattern=False,
        )
