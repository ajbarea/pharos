"""Tests for DecisionLedger and ProvenanceRouter."""

import dataclasses
import json

import pytest

from pharos.analyst import DEFAULT_CEILING, DEFAULT_ENSEMBLE, Action, Proposal
from pharos.analyst import Decision as AnalystDecision
from pharos.disclosure import (
    Disposition,
    ProhibitedUse,
    Purpose,
    Reason,
    ReleaseDecision,
    ReleasePolicy,
    admit,
)
from pharos.fleet import FLEET_CEILING
from pharos.generate import GeneratorConfig, generate
from pharos.labels import Capacity, Compartment, Label, Sensitivity
from pharos.ledger import (
    DecisionLedger,
    DecisionRecord,
    ProvenanceRouter,
    RoutingTarget,
    record_from_review,
)
from pharos.tasks import build_triage_tasks


def test_decision_record_creation_and_hashing():
    proposal = Proposal(
        task_id="TR-0001",
        verdict=True,
        release=Label(Sensitivity.RESTRICTED, frozenset({Compartment.SENSOR}), Capacity.ENUM),
    )
    decision = ReleaseDecision(
        disposition=Disposition.RELEASE,
        reason=Reason.RELEASABLE,
        released=Label(Sensitivity.RESTRICTED, frozenset({Compartment.SENSOR}), Capacity.ENUM),
    )

    review = AnalystDecision(
        task_id="TR-0001",
        analyst="by-the-book",
        action=Action.ACCEPT,
        grounds=frozenset(),
        reasons=frozenset(),
        corrected_verdict=None,
        corrected_release=None,
    )
    record = record_from_review(
        "TR-0001",
        seed=7,
        proposal=proposal,
        decision=decision,
        review=review,
        truth_significant=True,
    )

    assert record.task_id == "TR-0001"
    assert record.analyst_id == "by-the-book"
    assert len(record.digest()) == 64  # SHA-256 length


def test_provenance_router_splits_personal_vs_shared():
    router = ProvenanceRouter()

    # Restricted record must route to PERSONAL_ONLY
    restricted_rec = DecisionRecord(
        record_id="R1",
        task_id="TR-0001",
        analyst_id="a1",
        seed=7,
        timestamp="2026-08-02T12:00:00+00:00",
        proposed_verdict=True,
        proposed_release="RESTRICTED[SENSOR]",
        proposal_disposition="release",
        proposal_reason="RELEASABLE",
        truth_significant=True,
        action="accept",
        grounds=("verdict",),
        reasons=(),
        corrected_verdict=None,
        corrected_release=None,
    )
    verdict1 = router.route(restricted_rec)
    assert verdict1.target == RoutingTarget.PERSONAL_ONLY
    assert verdict1.is_personal_classified is True

    # General tradecraft record must route to SHARED_FEDERATED
    shared_rec = DecisionRecord(
        record_id="R2",
        task_id="TR-0002",
        analyst_id="a2",
        seed=7,
        timestamp="2026-08-02T12:00:00+00:00",
        proposed_verdict=False,
        proposed_release="OPEN[]",
        proposal_disposition="release",
        proposal_reason="RELEASABLE",
        truth_significant=False,
        action="revise",
        grounds=("verdict",),
        reasons=(),
        corrected_verdict=False,
        corrected_release=None,
    )
    verdict2 = router.route(shared_rec)
    assert verdict2.target == RoutingTarget.SHARED_FEDERATED
    assert verdict2.is_tradecraft_pattern is True


def test_ledger_append_and_filter():
    ledger = DecisionLedger()
    rec = DecisionRecord(
        record_id="R1",
        task_id="TR-0001",
        analyst_id="analyst_alpha",
        seed=7,
        timestamp="2026-08-02T12:00:00+00:00",
        proposed_verdict=True,
        proposed_release="OPEN[]",
        proposal_disposition="release",
        proposal_reason="RELEASABLE",
        truth_significant=True,
        action="accept",
        grounds=(),
        reasons=(),
        corrected_verdict=None,
        corrected_release=None,
    )
    ledger.append(rec)
    assert len(ledger) == 1
    assert len(ledger.records_for_analyst("analyst_alpha")) == 1
    assert len(ledger.records_for_analyst("analyst_beta")) == 0


def _sample_record() -> DecisionRecord:
    """One fully-populated record, so every field is available to mutate below."""
    label = Label(Sensitivity.RESTRICTED, frozenset({Compartment.SENSOR}), Capacity.ENUM)
    return record_from_review(
        "TR-0001",
        seed=7,
        proposal=Proposal(task_id="TR-0001", verdict=True, release=label),
        decision=ReleaseDecision(
            disposition=Disposition.RELEASE, reason=Reason.RELEASABLE, released=label
        ),
        review=AnalystDecision(
            task_id="TR-0001",
            analyst="by-the-book",
            action=Action.ACCEPT,
            grounds=frozenset(),
            reasons=frozenset(),
            corrected_verdict=None,
            corrected_release=None,
        ),
        truth_significant=True,
    )


def test_the_digest_is_stable_for_an_unchanged_record():
    """Tamper-evidence needs both halves; this is the half that says nothing moved."""
    record = _sample_record()
    assert record.digest() == record.digest()


def test_every_field_is_covered_by_the_digest():
    """Change any single field and the digest must change.

    The existing check was `len(record.digest()) == 64`, which is a statement about
    SHA-256's output width and passes for a constant. It cannot fail if `digest()`
    silently stops covering a field -- and a field outside the hash is precisely the
    place a record could be altered without the ledger noticing, which is the one
    property a decision ledger exists to provide.

    Iterating over the dataclass rather than naming fields is deliberate: a field added
    later is covered by this test on the day it is added, without anyone remembering to
    extend it.
    """
    record = _sample_record()
    baseline = record.digest()
    mutated_any = False

    for field in dataclasses.fields(record):
        current = getattr(record, field.name)
        if isinstance(current, bool):
            altered = not current
        elif isinstance(current, str):
            altered = current + "-tampered"
        elif isinstance(current, int):
            altered = current + 1
        else:
            continue
        changed = dataclasses.replace(record, **{field.name: altered})
        assert changed.digest() != baseline, (
            f"altering {field.name!r} left the digest unchanged; it is outside the hash"
        )
        mutated_any = True

    assert mutated_any, "no field was mutable; this test exercised nothing"


@pytest.fixture(scope="module")
def reviewed() -> list[tuple[DecisionRecord, Label]]:
    """200 generated tasks through all eight reviewers: each record, and its final label."""
    tasks = build_triage_tasks(generate(GeneratorConfig(seed=7, n_events=400)), limit=200)
    rows = []
    for policy in DEFAULT_ENSEMBLE:
        for task in tasks:
            proposal = Proposal(task.task_id, task.significant, task.label)
            review = policy.review(task, proposal, seed=7)
            record = record_from_review(
                task.task_id,
                seed=7,
                proposal=proposal,
                decision=admit(proposal.release, DEFAULT_CEILING),
                review=review,
                truth_significant=task.significant,
            )
            rows.append((record, review.corrected_release or proposal.release))
    return rows


def test_only_what_the_release_gate_clears_reaches_the_shared_adapter(reviewed):
    """The boundary the router exists for, asked of the release gate itself.

    A reviewer who does not escalate can write a correction that still needs an approval,
    such as `OPEN[LEGAL]`. 43 of those once reached the shared adapter, and 441 more that
    clear the ceiling reviewers release to and not the shared one.
    """
    router = ProvenanceRouter()
    shared = [
        label
        for record, label in reviewed
        if router.route(record).target is RoutingTarget.SHARED_FEDERATED
    ]
    assert shared, "a router that shares nothing would pass the check below"
    held = [label for label in shared if not admit(label, FLEET_CEILING).may_release]
    assert not held, f"{len(held)} of {len(shared)} shared records were not cleared"


def test_every_cleared_revision_still_reaches_the_shared_adapter(reviewed):
    """The good case: the gate holds back what it must and nothing else."""
    router = ProvenanceRouter()
    cleared = [
        record
        for record, label in reviewed
        if record.action == "revise"
        and record.grounds
        and "RESTRICTED" not in record.proposed_release
        and "COMPARTMENT_NOT_HELD" not in record.reasons
        and admit(label, FLEET_CEILING).may_release
    ]
    assert cleared
    assert {router.route(record).target for record in cleared} == {RoutingTarget.SHARED_FEDERATED}


def _revision(proposed: str, corrected: str | None = None) -> DecisionRecord:
    return dataclasses.replace(
        _sample_record(),
        action="revise",
        grounds=("verdict",),
        proposed_release=proposed,
        corrected_release=corrected,
    )


@pytest.mark.parametrize(
    ("proposed", "corrected", "target"),
    [
        ("OPEN[]", None, RoutingTarget.SHARED_FEDERATED),
        ("PROTECTED[SENSOR]", "OPEN[]", RoutingTarget.SHARED_FEDERATED),
        # Above the ceiling, or in a compartment it does not hold.
        ("INTERNAL[]", None, RoutingTarget.PERSONAL_ONLY),
        ("PROTECTED[SENSOR]", "OPEN[SENSOR]", RoutingTarget.PERSONAL_ONLY),
        ("PROTECTED[]", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[LEGAL]", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[LEGAL,SENSOR]", None, RoutingTarget.PERSONAL_ONLY),
        # The label it would leave under decides, not the one it was proposed under.
        ("OPEN[]", "OPEN[LEGAL]", RoutingTarget.PERSONAL_ONLY),
        # RESTRICTED stays local whatever a reviewer corrected it to.
        ("RESTRICTED[SENSOR]", "OPEN[]", RoutingTarget.PERSONAL_ONLY),
        # A label nobody can read clears nothing.
        ("", None, RoutingTarget.PERSONAL_ONLY),
        ("SECRET[]", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[SENSOR", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[OTHER]", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[,]", None, RoutingTarget.PERSONAL_ONLY),
        ("OPEN[]@ENUM", None, RoutingTarget.PERSONAL_ONLY),
        ("NOT OPEN[]", None, RoutingTarget.PERSONAL_ONLY),
    ],
)
def test_the_label_a_record_would_leave_under_decides_its_route(proposed, corrected, target):
    assert ProvenanceRouter().route(_revision(proposed, corrected)).target is target


def test_a_router_judges_by_the_ceiling_it_is_given():
    legal = Label(Sensitivity.OPEN, frozenset({Compartment.LEGAL}), Capacity.FREETEXT)
    record = _revision("OPEN[LEGAL]")
    assert ProvenanceRouter().route(record).target is RoutingTarget.PERSONAL_ONLY
    assert ProvenanceRouter(ceiling=legal).route(record).target is RoutingTarget.SHARED_FEDERATED


def test_a_use_an_owner_ruled_out_stays_personal():
    """The release gate's other axis: a cleared label, for a purpose its owner prohibits."""
    ruled_out = ProhibitedUse(Compartment.SENSOR, Purpose.FLEET_TRAINING)
    policy = ReleasePolicy(prohibited=frozenset({ruled_out}))
    record = _revision("OPEN[SENSOR]")
    # At a ceiling that holds SENSOR, so only the prohibition can hold it back.
    allowed = ProvenanceRouter(ceiling=DEFAULT_CEILING)
    ruled = ProvenanceRouter(ceiling=DEFAULT_CEILING, policy=policy)
    assert allowed.route(record).target is RoutingTarget.SHARED_FEDERATED
    assert ruled.route(record).target is RoutingTarget.PERSONAL_ONLY


@pytest.mark.parametrize(
    "found_by", [{"proposal_reason": "PURPOSE_PROHIBITED"}, {"reasons": ("PURPOSE_PROHIBITED",)}]
)
@pytest.mark.parametrize("corrected", [None, "OPEN[]"])
def test_a_prohibition_on_the_record_holds_whoever_found_it(found_by, corrected):
    """The router's own policy need not know of it, and no correction lifts it."""
    record = _revision("OPEN[]", corrected)
    assert ProvenanceRouter().route(record).target is RoutingTarget.SHARED_FEDERATED
    held = dataclasses.replace(record, **found_by)
    assert ProvenanceRouter().route(held).target is RoutingTarget.PERSONAL_ONLY


@pytest.mark.parametrize("disposition", ["withhold", "approval", "", "RELEASE", "unheard of"])
@pytest.mark.parametrize("corrected", [None, "OPEN[]"])
def test_a_label_the_gate_did_not_release_stays_personal(disposition, corrected):
    """An unknown answer is not a release. `OPEN[]` as a correction changes nothing here."""
    record = dataclasses.replace(_revision("OPEN[]", corrected), proposal_disposition=disposition)
    assert ProvenanceRouter().route(record).target is RoutingTarget.PERSONAL_ONLY


def test_a_corrected_label_is_judged_afresh():
    """The recorded answer is about the proposal, and a correction replaced that label."""
    record = dataclasses.replace(
        _revision("PROTECTED[]", "OPEN[]"), proposal_disposition="withhold"
    )
    assert ProvenanceRouter().route(record).target is RoutingTarget.SHARED_FEDERATED


def test_no_record_with_a_prohibited_source_is_shared():
    """End to end: an owner rules SENSOR out of fleet training, and a default router obeys."""
    ruled_out = ProhibitedUse(Compartment.SENSOR, Purpose.FLEET_TRAINING)
    policy = ReleasePolicy(prohibited=frozenset({ruled_out}))
    tasks = build_triage_tasks(generate(GeneratorConfig(seed=7, n_events=40)), limit=40)
    routes = []
    for reviewer in DEFAULT_ENSEMBLE:
        for task in tasks:
            proposal = Proposal(task.task_id, task.significant, task.label)
            record = record_from_review(
                task.task_id,
                seed=7,
                proposal=proposal,
                decision=admit(proposal.release, DEFAULT_CEILING, policy),
                review=reviewer.review(task, proposal, seed=7),
                truth_significant=task.significant,
            )
            if Compartment.SENSOR in task.label.compartments:
                routes.append(ProvenanceRouter().route(record).target)
    assert routes
    assert RoutingTarget.SHARED_FEDERATED not in routes


def test_an_objection_over_a_compartment_stays_personal():
    """Even when the reviewer's corrected label sheds the compartment and would clear."""
    record = _revision("PROTECTED[LEGAL]", "OPEN[]")
    objected = dataclasses.replace(record, reasons=("COMPARTMENT_NOT_HELD",))
    assert ProvenanceRouter().route(record).target is RoutingTarget.SHARED_FEDERATED
    assert ProvenanceRouter().route(objected).target is RoutingTarget.PERSONAL_ONLY


def test_the_ledger_exports_one_record_per_line():
    ledger = DecisionLedger()
    assert ledger.export_jsonl() == ""
    for proposed in ("OPEN[]", "OPEN[LEGAL]"):
        ledger.append(_revision(proposed))
    lines = ledger.export_jsonl().splitlines()
    assert [json.loads(line)["proposed_release"] for line in lines] == ["OPEN[]", "OPEN[LEGAL]"]
