"""The documentation site says what the results say, and keeps what links to it working.

`test_scripts.py` holds the generated blocks to the committed artifacts and
`test_docs_claims.py` holds the prose to the code. This file covers the figures, the page
of each finding, and the index agents read.
"""

import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RECORDS = sorted((DOCS / "findings").glob("*.md"))
sys.path.insert(0, str(ROOT / "scripts"))

import docs_figures as figures  # noqa: E402

from pharos.detect import detect_facts  # noqa: E402
from pharos.generate import generate  # noqa: E402
from pharos.tasks import build_triage_tasks  # noqa: E402
from pharos.world import SIGNIFICANT_PATTERN  # noqa: E402


def result(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def lead(path: Path) -> str | None:
    found = re.search(r"^description: (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return str(found[1]) if found else None


def plain(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


# ------------------------------------------------------------------ figures

DRAWN = sorted(set(figures.FIGURES) - {"findings-list"})
#: These two draw the generated corpus, so they read no result file.
FROM_RESULTS = sorted(set(DRAWN) - {"sector-light", "sector-light-reference", "sample-case"})


@pytest.mark.parametrize("name", DRAWN)
def test_a_figure_is_one_html_block_with_a_title_and_a_caption(name):
    """Markdown ends an HTML block at the first empty line and prints the rest as text."""
    drawn = figures.FIGURES[name]()
    assert drawn.startswith("<figure") and drawn.endswith("</figure>")
    assert all(line.strip() for line in drawn.splitlines())
    assert 'class="chart-title"' in drawn and "<figcaption>" in drawn
    for tag in ("figure", "ul", "ol", "li", "p", "span", "g", "svg"):
        opened = len(re.findall(rf"<{tag}[ >]", drawn))
        assert opened == drawn.count(f"</{tag}>"), f"{name}: <{tag}> is not closed"


@pytest.mark.parametrize("name", FROM_RESULTS)
def test_a_figure_refuses_to_draw_without_its_result_file(name, monkeypatch):
    monkeypatch.setattr(figures, "RESULTS", figures.ROOT / "no-such-results-dir")
    with pytest.raises(SystemExit) as raised:
        figures.FIGURES[name]()
    assert raised.value.code == 2


def test_the_sector_chart_counts_what_each_reader_dominates():
    drawn = figures.sector_light()
    reports = generate(figures.CORPUS)
    seen = []
    for i, (_, level, compartment, _) in enumerate(figures.READERS, 1):
        reader = figures._reader(level, compartment)
        allowed = sum(reader.dominates(report.label) for report in reports)
        assert f"May read {allowed} of {len(reports)} reports." in drawn
        lit = re.findall(rf'<g class="dots [^"]*\br{i}\b[^"]*">(.*?)</g>', drawn)
        assert sum(group.count("<circle") for group in lit) == allowed
        seen.append(allowed)
    assert drawn.count('r="4.6"') == len(reports), "a report has no dot"
    # The notes beside the choices say these two things in words.
    partner, liaison, sensor, _ = (figures._reader(r[1], r[2]) for r in figures.READERS)
    assert not partner.dominates(liaison) and not liaison.dominates(partner)
    assert sensor.sensitivity == partner.sensitivity - 1 and seen[2] == max(seen)


def test_no_two_dots_of_the_sector_chart_touch():
    """A dot has radius 4.6, so two closer than 9.2 read as one report."""
    drawn = figures.sector_light()
    dots = [
        (float(x), float(y)) for x, y in re.findall(r'<circle cx="(\S+)" cy="(\S+)" r="4.6"', drawn)
    ]
    closest = min(
        ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
        for i, (ax, ay) in enumerate(dots)
        for bx, by in dots[:i]
    )
    assert closest > 9.2


def test_the_sample_case_is_the_case_its_words_describe():
    drawn = figures.sample_case()
    tasks = {task.task_id: task for task in build_triage_tasks(generate(figures.CORPUS))}
    task = tasks[figures.CASE]
    for report in task.sources:
        assert report.text in plain(drawn).replace(" . ", ". ") or plain(report.text) in plain(
            drawn
        )
    facts = [detect_facts(report.text) & SIGNIFICANT_PATTERN for report in task.sources]
    assert task.significant and frozenset().union(*facts) == SIGNIFICANT_PATTERN
    assert all(found != SIGNIFICANT_PATTERN for found in facts), "one report shows all three"


def test_the_figures_print_the_numbers_in_the_result_files():
    copies = plain(figures.agent_copies_reviewer())
    for name in figures.REVIEWERS:
        payload = result(f"review_adapter-{name}")
        assert figures._percent(payload["adapter"]["accuracy"]) in copies
        assert figures._percent(payload["teacher"]["train_target_agreement"]) in copies
    cliff = plain(figures.majority_cliff())
    for row in result("consensus_reliability")["grid"]:
        assert f"{figures._percent(row['consensus'])} {row['n_wrong']}" in cliff


@pytest.mark.parametrize(
    ("value", "shown"), [(1.0, "100%"), (0.9967, ">99%"), (0.8553, "86%"), (0.0, "0%")]
)
def test_a_share_is_not_rounded_up_to_certain(value, shown):
    assert figures._percent(value) == shown


# ------------------------------------------------------------------ the numbers of #141


def test_the_ranges_the_prose_quotes_are_the_ones_measured():
    """Three sentences kept a number from one corpus after eight had replaced it."""
    low, high = result("corpus_sensitivity")["auditable_pool_range"]
    for page in (DOCS / "findings" / "20-where-to-audit.md", ROOT / "README.md"):
        assert f"{low} to {high}" in re.sub(r"\s+", " ", page.read_text(encoding="utf-8"))

    record = re.sub(
        r"\s+", " ", (DOCS / "findings" / "24-tipping-point.md").read_text(encoding="utf-8")
    )
    levels = json.dumps(result("governance_sensitivity"))
    assert "ranging 0.5773 to 0.7882" in record
    assert "0.5773" in levels and "0.7882" in levels


def test_an_audit_that_repairs_nothing_is_not_given_a_price():
    """Seven wrong of nine, checked by an authority wrong one time in five, never recovers."""
    import sync_docs_tables as tables

    payload = result("audit_policy")
    rows = tables.fallible_authority()
    assert "null" in json.dumps(payload) and "not repaired" in rows
    assert "None" not in rows


# ------------------------------------------------------------------ one page per finding


def test_every_record_is_listed_once_under_a_question():
    listed = Counter(member for _, members in figures.THEMES for member in members)
    assert set(listed) == {path.stem for path in RECORDS}
    assert set(listed.values()) == {1}


@pytest.mark.parametrize("path", RECORDS, ids=lambda path: path.stem)
def test_a_record_opens_with_the_sentence_the_index_shows(path):
    """One sentence, in four places: the page, its description, the index and llms.txt."""
    told = lead(path)
    assert told, "no description"
    body = re.sub(r"\s+", " ", path.read_text(encoding="utf-8").split("\n---\n", 1)[1])
    title = re.search(r"# (.+?) " + re.escape(told), body)
    assert title, "the page does not open with its description"
    assert told in (DOCS / "findings.md").read_text(encoding="utf-8")


def test_an_old_link_to_a_finding_still_lands():
    """Every anchor the one long page had, apart from two that named no result."""
    page = (DOCS / "findings.md").read_text(encoding="utf-8")
    anchors = set(re.findall(r'<span id="([^"]+)">', page))
    anchors |= {figures.slug(title) for title in re.findall(r"^#+ (.+)$", page, re.MULTILINE)}
    for path in RECORDS:
        text = path.read_text(encoding="utf-8")
        for title in re.findall(r"^##? (.+)$", text, re.MULTILINE):
            assert figures.slug(title) in anchors, f"{path.stem}: {title}"


# ------------------------------------------------------------------ the index agents read


def test_llms_txt_lists_every_page_with_its_own_description():
    """Zensical publishes llms.txt from this table, and it does not read `description:`."""
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]
    sections = config["plugins"]["llmstxt"]["sections"].values()
    listed = {page: text for pages in sections for entry in pages for page, text in entry.items()}
    wanted = {path.relative_to(DOCS).as_posix(): lead(path) for path in DOCS.rglob("*.md")}
    del wanted["index.md"]  # the home page is the summary at the top of llms.txt
    assert listed == wanted
