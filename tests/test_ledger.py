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


#: Every way a ban, two labels and a recorded decision can meet, at a ceiling that holds
#: both compartments, so only the ban, the level and the record can keep one personal.
#: Each row is one proposed label, first with SENSOR free and then with it banned from fleet
#: training. Each cell is one corrected label, and says which recorded decisions share the
#: record: `any` of them, only a `release`, or none (`-`). A recorded prohibition shares none.
CORRECTED = (None, "OPEN[]", "OPEN[SENSOR]", "OPEN[LEGAL]", "OPEN[")
ROUTES = {
    "OPEN[]": ("release release any any -", "release release - any -"),
    "OPEN[SENSOR]": ("release any release any -", "- - - - -"),
    "OPEN[LEGAL,SENSOR]": ("release any any any -", "- - - - -"),
    "PROTECTED[]": ("- any any any -", "- any - any -"),
    "OPEN[LEGAL": ("- - - - -", "- - - - -"),
}
DECISIONS = {
    "release": ("release", "RELEASABLE", ()),
    "approval": ("approval", "COMPARTMENT_NOT_HELD", ()),
    "withhold": ("withhold", "LEVEL_ABOVE_CEILING", ()),
    "missing": ("", "", ()),
    "wrong case": ("RELEASE", "RELEASABLE", ()),
    "unknown": ("unheard of", "UNHEARD_OF", ()),
    "banned by the gate": ("withhold", "PURPOSE_PROHIBITED", ()),
    "banned by the reviewer": ("release", "RELEASABLE", ("PURPOSE_PROHIBITED",)),
}


def _bans(*purposes: Purpose) -> ReleasePolicy:
    return ReleasePolicy(
        prohibited=frozenset(ProhibitedUse(Compartment.SENSOR, purpose) for purpose in purposes)
    )


@pytest.mark.parametrize("proposed", ROUTES)
def test_a_ban_holds_whatever_a_reviewer_corrects(proposed):
    held = frozenset({Compartment.LEGAL, Compartment.SENSOR})
    ceiling = Label(Sensitivity.INTERNAL, held, Capacity.FREETEXT)
    free, banned = ROUTES[proposed]
    policies = (
        ("nothing", ReleasePolicy(), free),
        ("another purpose", _bans(Purpose.INCIDENT_REVIEW), free),
        ("fleet training", _bans(Purpose.FLEET_TRAINING), banned),
    )
    wrong = []
    for name, policy, cells in policies:
        router = ProvenanceRouter(ceiling=ceiling, policy=policy)
        for corrected, cell in zip(CORRECTED, cells.split(), strict=True):
            for decision, (disposition, reason, reasons) in DECISIONS.items():
                record = dataclasses.replace(
                    _revision(proposed, corrected),
                    proposal_disposition=disposition,
                    proposal_reason=reason,
                    reasons=reasons,
                )
                shared = router.route(record).target is RoutingTarget.SHARED_FEDERATED
                expected = not decision.startswith("banned") and cell in ("any", decision)
                if shared is not expected:
                    wrong.append((name, corrected, decision, "shared" if shared else "personal"))
    assert wrong == []


@pytest.mark.parametrize(
    ("gate", "router"),
    [
        (_bans(Purpose.FLEET_TRAINING), ProvenanceRouter()),
        (ReleasePolicy(), ProvenanceRouter(policy=_bans(Purpose.FLEET_TRAINING))),
    ],
    ids=["the gate knows of the ban", "the router knows of the ban"],
)
def test_no_record_with_a_prohibited_source_is_shared(gate, router):
    """End to end, whoever knows of the ban. Reviewers here correct some labels to `OPEN[]`."""
    tasks = build_triage_tasks(generate(GeneratorConfig(seed=7, n_events=40)), limit=40)
    routes = []
    for reviewer in DEFAULT_ENSEMBLE:
        for task in tasks:
            proposal = Proposal(task.task_id, task.significant, task.label)
            record = record_from_review(
                task.task_id,
                seed=7,
                proposal=proposal,
                decision=admit(proposal.release, DEFAULT_CEILING, gate),
                review=reviewer.review(task, proposal, seed=7),
                truth_significant=task.significant,
            )
            if Compartment.SENSOR in task.label.compartments:
                routes.append(router.route(record).target)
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
