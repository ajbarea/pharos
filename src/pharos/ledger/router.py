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

from pharos.analyst import DEFAULT_CEILING
from pharos.disclosure import DEFAULT_RELEASE_POLICY, ReleasePolicy, admit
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
    needs an approval stays personal, like one that may never leave. A record proposed at
    RESTRICTED, or objected to over a compartment, stays personal even when its corrected
    label would clear.
    """

    def __init__(
        self, *, ceiling: Label = DEFAULT_CEILING, policy: ReleasePolicy = DEFAULT_RELEASE_POLICY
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
        has_compartment_reason = "COMPARTMENT_NOT_HELD" in record.reasons

        if is_restricted or has_compartment_reason:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="Carries RESTRICTED sensitivity or compartment need-to-know; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 3. Ask the release gate about the label this record would leave under
        release = record.final_release()
        if release is None or not admit(release, self._ceiling, self._policy).may_release:
            return RoutingVerdict(
                target=RoutingTarget.PERSONAL_ONLY,
                reason="The release gate does not clear this record's label; personal adapter only",
                is_personal_classified=True,
                is_tradecraft_pattern=False,
            )

        # 4. Check for general tradecraft failure avoidance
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
