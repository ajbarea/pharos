"""The documentation site says what the results say, and keeps what links to it working.

`test_scripts.py` holds the generated blocks to the committed artifacts and
`test_docs_claims.py` holds the prose to the code. This file covers the figures, the page
of each finding, and the index agents read.
"""

import json
import re
import shutil
import subprocess
import sys
import tomllib
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, override
from urllib.parse import unquote, urljoin, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RECORDS = sorted((DOCS / "findings").glob("*.md"))
sys.path.insert(0, str(ROOT / "scripts"))

import docs_figures as figures  # noqa: E402
import sync_docs_tables as tables  # noqa: E402

from pharos.detect import detect_facts  # noqa: E402
from pharos.generate import generate  # noqa: E402
from pharos.manifest import MAX_SURFACE_BASELINE  # noqa: E402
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


# ------------------------------------------------------------------ the links as built


class Links(HTMLParser):
    """What one built page points at, and the anchors it offers."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.targets: list[str] = []
        self.anchors: set[str] = set()
        self.feed(html)

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value and name in ("href", "src"):
                self.targets.append(value)
            elif value and name in ("id", "name"):
                self.anchors.add(value)


def broken_links(site: Path, url: str) -> list[str]:
    """Every link of a built site that leaves it by a relative path, or lands on nothing.

    The address is worked out as a browser does it, so a `../` too many shows up here. The
    build's own check reads Markdown links and passes over the ones in raw HTML.
    """
    root = urlsplit(url)
    pages = {path: Links(path.read_text(encoding="utf-8")) for path in site.rglob("*.html")}
    faults = []
    for path, page in pages.items():
        name = path.relative_to(site).as_posix()
        for link in page.targets:
            to = urlsplit(urljoin(url + name.removesuffix("index.html"), link))
            if to.scheme not in ("http", "https"):
                continue
            if to.netloc != root.netloc or not to.path.startswith(root.path):
                if not urlsplit(link).netloc:
                    faults.append(f"{name}: {link} leaves the site")
                continue
            target = site / unquote(to.path.removeprefix(root.path))
            if target.is_dir() or to.path.endswith("/"):
                target /= "index.html"
            if not target.is_file():
                faults.append(f"{name}: {link} has no target")
            # The explorer reads its fragment as settings, so it is not an anchor there.
            elif (
                to.fragment
                and target in pages
                and target.parent.name != "explorer"
                and unquote(to.fragment) not in pages[target].anchors
            ):
                faults.append(f"{name}: {link} has no such anchor")
    return faults


def test_every_internal_link_of_the_built_site_lands(tmp_path):
    """Built here from a copy, because the drawing of a diagram needs Node and a link does not."""
    for folder in ("docs", "overrides", "docs_hooks"):
        shutil.copytree(
            ROOT / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns("explorer", "node_modules", "__pycache__"),
        )
    explorer = tmp_path / "docs" / "explorer" / "index.html"
    explorer.parent.mkdir()
    explorer.write_text("<!doctype html><title>Explorer</title>", encoding="utf-8")
    config = (ROOT / "zensical.toml").read_text(encoding="utf-8")
    drawn, source = "docs_hooks.mermaid_svg.fence", "pymdownx.superfences.fence_code_format"
    assert drawn in config
    (tmp_path / "zensical.toml").write_text(config.replace(drawn, source), encoding="utf-8")
    built = subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--clean", "--strict"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, built.stdout + built.stderr

    site = tmp_path / "site"
    assert len(list(site.rglob("*.html"))) > len(RECORDS)
    lattice = (site / "reference" / "label-lattice" / "index.html").read_text(encoding="utf-8")
    assert lattice.count("explorer/#tab=lattice") == len(figures.READERS)
    assert not broken_links(site, tomllib.loads(config)["project"]["site_url"])


@pytest.mark.parametrize(
    ("link", "fault"),
    [
        ("../explorer/#tab=lattice", None),
        ("../../explorer/#tab=lattice", "leaves the site"),
        ("/elsewhere/", "leaves the site"),
        ("../gone/", "has no target"),
        ("../#part", None),
        ("../#no-such-part", "has no such anchor"),
        ("https://ajbarea.github.io/pharos/gone/", "has no target"),
        ("https://ajbarea.github.io/another-site/", None),
        ("mailto:someone@example.org", None),
    ],
)
def test_the_link_check_tells_a_broken_link_from_a_good_one(link, fault, tmp_path):
    for name, html in {
        "index.html": '<h2 id="part"></h2>',
        "explorer/index.html": "",
        "page/index.html": f'<a href="{link}">x</a>',
    }.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(html, encoding="utf-8")
    faults = broken_links(tmp_path, "https://ajbarea.github.io/pharos/")
    assert faults == ([f"page/index.html: {link} {fault}"] if fault else [])


# ------------------------------------------------------------------ generated blocks


def test_every_page_carries_the_blocks_its_list_names():
    for path in DOCS.rglob("*.md"):
        page = path.relative_to(DOCS).as_posix()
        assert not tables.marker_faults(page, path.read_text(encoding="utf-8"))
    placed = {name for names in tables.PLACES.values() for name in names}
    assert placed == set(tables.BLOCKS) | set(tables.FIGURES)


BEGIN, END = "<!-- BEGIN GENERATED: stream-leak -->", "<!-- END GENERATED: stream-leak -->"


@pytest.mark.parametrize(
    "damage",
    [
        {BEGIN: ""},
        {END: ""},
        {BEGIN: "", END: ""},
        {BEGIN: BEGIN.replace("BEGIN", "BEGN")},
        {END: END.replace("END", "EDN")},
        {BEGIN: BEGIN.replace("stream", "steam")},
        {END: END.replace("stream", "steam")},
        {BEGIN: BEGIN.replace("GENERATED", "GENERTED")},
        {BEGIN: f"{BEGIN}\n{BEGIN}"},
    ],
    ids=lambda damage: " and ".join(f"{new or 'nothing'}" for new in damage.values()),
)
def test_a_lost_or_misspelled_marker_fails_the_check(damage, monkeypatch, tmp_path, capsys):
    """Home with one marker damaged and the number under it changed, as a reader would see it."""
    shutil.copytree(
        DOCS, tmp_path / "docs", ignore=shutil.ignore_patterns("explorer", "assets", "stylesheets")
    )
    home = tmp_path / "docs" / "index.md"
    text = home.read_text(encoding="utf-8").replace("<b>82%</b>", "<b>12%</b>")
    for marker, replacement in damage.items():
        assert marker in text
        text = text.replace(marker, replacement)
    home.write_text(text, encoding="utf-8")
    monkeypatch.setattr(tables, "ROOT", tmp_path)
    monkeypatch.setattr(tables, "DOCS", tmp_path / "docs")
    for arguments in (["--check"], []):
        monkeypatch.setattr(sys, "argv", ["sync_docs_tables.py", *arguments])
        assert tables.main() == 1
        assert "index.md" in capsys.readouterr().err
    assert home.read_text(encoding="utf-8") == text, "a page with a broken marker was rewritten"


# ------------------------------------------------------------------ numbers typed by hand


def text_of(name: str) -> str:
    return re.sub(r"\s+", " ", (ROOT / name).read_text(encoding="utf-8"))


def test_the_auditable_pool_is_the_measured_one():
    audit = result("audit_policy")
    said = f"nly **{audit['auditable_pool']} of {audit['events']}** tasks"
    assert said in text_of("README.md")
    assert said in text_of("docs/findings/20-where-to-audit.md")


def test_the_gate_pages_show_the_measured_baseline_and_the_real_ceiling():
    """Seed 7 is the corpus `make gate` builds, and its baseline is saved at full precision."""
    baseline = f"{float(result('gate_determinism')['baselines']['7']['decimal']):.4f}"
    ceiling = f"{MAX_SURFACE_BASELINE:.2f}"
    for name in ("docs/reference/gate.md", "docs/getting-started.md"):
        page = text_of(name)
        assert re.findall(r"surface baseline ([\d.]+) \(ceiling ([\d.]+)\)", page) == [
            (baseline, ceiling)
        ]
    assert f'"value": {baseline}' in text_of("docs/getting-started.md")
    said = f"a surface baseline of {baseline} against a ceiling of {ceiling}"
    assert said in text_of("docs/findings/05-in-context-learning.md")
    assert f"at most {ceiling} " in text_of("docs/architecture.md")
    assert f"which is {ceiling}" in text_of("docs/reference/gate.md")


def test_the_numbers_in_a_lead_are_the_measured_ones():
    """A lead has no table under it to be generated, so its numbers are read back here."""
    told = {path.stem.split("-")[0]: lead(path) or "" for path in RECORDS}

    adapter = result("adapter_learnability")["adapter"]
    assert adapter["accuracy"] == 1.0
    assert f"no mistake on {adapter['n']} new cases" in told["06"]

    sweep = result("review_sweep")
    scores = {(c["threshold"], c["slip_rate"]): c["target_accuracy_mean"] for c in sweep["cells"]}
    careful = scores[2, 0.0]
    assert f"right in {careful:.0%} of cases" in told["08"]
    assert "slips in 1 case in 5" in told["08"]
    assert scores[3, 0.2] > careful > scores[3, 0.3]

    models = [
        result(f"triage_lift-{name}")
        for name in (
            "qwen2.5-3b",
            "llama3.2-3b",
            "qwen2.5-7b",
            "mistral-7b",
            "llama3.1-8b",
            "qwen2.5-14b",
        )
    ]
    small = min(model["accuracy"] for model in models[:2])
    assert small > max(model["accuracy"] for model in models[2:])
    assert {model["n_tasks"] for model in models} == {40} and "these 40 cases" in told["03b"]

    levels = {
        row["level"]: row["recovery"] for row in result("fleet_linkage")["by_clearance_level"]
    }
    top = levels.pop("RESTRICTED")
    assert top["low"] > 0.5 and all(share["high"] == 0 for share in levels.values())
    assert "most of the people with the highest clearance, and nobody else" in told["11"]

    vote = result("consensus_reliability")
    assert (vote["fleet"], vote["cliff_at"]) == (9, 5)
    assert "With nine analysts" in told["12"] and "when five of them" in told["12"]

    draws = result("corpus_sensitivity")
    shapes = draws["error_shape"]
    tried = sum(shape["decidable_cells"] for shape in shapes)
    wrong = tried - sum(shape["correct_predictions"] for shape in shapes)
    assert f"wrong response in {wrong} of the {tried} test settings where" in told["29"]

    everyone = [draw["compositions"]["9"]["reached"] for draw in draws["anchors"]]
    assert set(everyone) == {0} and "never rescued a fleet in which everyone" in told["19"]

    for draw in draws["blind"]:
        hits = draw["hit_rate_at_unanimity"]
        assert hits["channel"] > 0.5 > max(hits[p] for p in ("margin", "posterior", "consensus"))
    some = result("blind_spot")["audit_hit_rate"]["7"]
    assert some["margin"] == 1.0 and "If a few analysts still use the source" in told["23"]


def test_the_status_list_counts_the_results_that_may_not_be_quoted():
    status = text_of("docs/findings.md")
    models = [
        result(path.stem)["validity"]["quotable"]
        for path in (ROOT / "results").glob("triage_lift-*.json")
    ]
    prompts = [row["validity"]["quotable"] for row in result("learnability")["rows"]]
    assert (models.count(False), len(models)) == (4, 6) and not any(prompts)
    assert len(prompts) == 4
    assert "four of the six models in finding 3b and all four prompts in finding 5" in status
