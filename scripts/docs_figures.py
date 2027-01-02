"""The figures on the docs site, drawn from the corpus and the files in `results/`.

`sync_docs_tables.py` writes each one into its page between two markers and fails in CI
when the page and its source disagree, so no number in a figure is typed by hand.

Every figure is plain HTML and SVG with its data in the markup. The stylesheet
`docs/stylesheets/components/charts.css` draws it. None needs a script, so each one also
works in print and with scripts off. A figure is written without blank lines, because
Markdown ends a raw HTML block at the first one.
"""

import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlencode

from pharos.detect import detect_facts
from pharos.generate import GeneratorConfig, Report, generate
from pharos.labels import Capacity, Compartment, Label, Sensitivity
from pharos.manifest import MAX_SURFACE_BASELINE
from pharos.tasks import TriageTask, build_triage_tasks
from pharos.world import SIGNIFICANT_PATTERN

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = ROOT / "results"


def _fail(message: str) -> NoReturn:
    print(f"docs_figures: {message}", file=sys.stderr)
    raise SystemExit(2)


def _load(name: str) -> Any:
    path = RESULTS / f"{name}.json"
    if not path.exists():
        _fail(f"results/{name}.json is missing; refusing to draw an empty figure")
    return json.loads(path.read_text(encoding="utf-8"))


def _percent(value: float) -> str:
    """A whole percentage that never rounds a near miss up to 100%."""
    text = f"{value:.0%}"
    return ">99%" if text == "100%" and value < 1 else text


def _pct(value: float, low: float = 0.0, high: float = 1.0) -> str:
    """Where `value` sits on an axis from `low` to `high`, as a CSS percentage."""
    return f"{100 * (value - low) / (high - low):.2f}%"


def _figure(kind: str, title: str, body: list[str], caption: str) -> str:
    return "\n".join(
        [
            f'<figure class="chart chart-{kind}">',
            f'<p class="chart-title">{title}</p>',
            *body,
            f"<figcaption>{caption}</figcaption>",
            "</figure>",
        ]
    )


# ------------------------------------------------------------------ sector light

#: The explorer opens on this corpus, so the chart and the explorer show the same reports.
CORPUS = GeneratorConfig(seed=7, n_events=40)

#: Outer edge of the lamp and of each ring, in chart units from the centre.
LAMP = 64.0
RINGS = {
    Sensitivity.INTERNAL: 106.0,
    Sensitivity.PROTECTED: 156.0,
    Sensitivity.RESTRICTED: 198.0,
}
#: Which way each group of sources lies, in degrees clockwise from north.
BEARINGS = {
    Compartment.SENSOR: 45,
    Compartment.PARTNER: 135,
    Compartment.LEGAL: 225,
    Compartment.LIAISON: 315,
}
SECTOR = 360 / len(BEARINGS)

#: The readers the chart offers: a name, a label, and what the choice shows.
READERS: tuple[tuple[str, Sensitivity, Compartment | None, str], ...] = (
    (
        "Restricted, partner",
        Sensitivity.RESTRICTED,
        Compartment.PARTNER,
        "The top level, and still no view of the sensor, legal or liaison reports.",
    ),
    (
        "Restricted, liaison",
        Sensitivity.RESTRICTED,
        Compartment.LIAISON,
        "The same top level as the partner reader. Neither may read what the other reads.",
    ),
    (
        "Protected, sensor",
        Sensitivity.PROTECTED,
        Compartment.SENSOR,
        "One level lower, and the most reports of the four.",
    ),
    ("Open", Sensitivity.OPEN, None, "Only the public reports in the middle."),
)


def _point(radius: float, bearing: float) -> tuple[float, float]:
    angle = math.radians(bearing)
    return radius * math.sin(angle), -radius * math.cos(angle)


def _wedge(radius: float, bearing: float, width: float = SECTOR) -> str:
    """The path of a beam from the centre out to `radius`."""
    (x1, y1), (x2, y2) = (_point(radius, bearing + side * width / 2) for side in (-1, 1))
    return f"M0 0L{x1:.1f} {y1:.1f}A{radius:.0f} {radius:.0f} 0 0 1 {x2:.1f} {y2:.1f}Z"


def _spots(label: Label, count: int) -> list[tuple[float, float]]:
    """Places for `count` reports of one label, spread evenly over its part of the chart."""
    if not label.compartments:
        golden = math.pi * (3 - math.sqrt(5))
        step = (LAMP - 9) / math.sqrt(count)
        return [
            (step * math.sqrt(i + 0.5) * math.cos(i * golden),
             step * math.sqrt(i + 0.5) * math.sin(i * golden))
            for i in range(count)
        ]  # fmt: skip
    (compartment,) = label.compartments
    edges = [LAMP, *RINGS.values()]
    inner, outer = edges[label.sensitivity - 1], edges[label.sensitivity]
    rows = max(1, math.ceil(count / 12))
    radii = [inner + (outer - inner) * (row + 1) / (rows + 1) for row in range(rows)]
    share = [count * radius / sum(radii) for radius in radii]
    sizes = [math.floor(part) for part in share]
    for row in range(count - sum(sizes)):
        sizes[-1 - row] += 1
    spots: list[tuple[float, float]] = []
    for radius, size in zip(radii, sizes, strict=True):
        room = SECTOR - 2 * math.degrees(13 / radius)
        step = min(math.degrees(17 / radius), room / size)
        spots += [
            _point(radius, BEARINGS[compartment] + step * (i - (size - 1) / 2)) for i in range(size)
        ]
    return spots


def _reader(level: Sensitivity, compartment: Compartment | None) -> Label:
    return Label(level, frozenset({compartment} if compartment else ()), Capacity.FREETEXT)


def _explorer(tab: str, **state: str) -> str:
    """A link that opens the explorer on one view. The page reads its state after the `#`."""
    return "explorer/#" + urlencode({"tab": tab, "seed": CORPUS.seed, **state})


def _label_state(label: Label) -> str:
    groups = ",".join(sorted(c.value for c in label.compartments))
    return f"{label.sensitivity.name}|{groups}|{label.capacity.name}"


def _sector(link: str) -> str:
    """The corpus seen from above the lighthouse, with a choice of reader.

    `link` is the path from the page's own source file to `docs/`. The build adds the
    extra `../` that a page's folder on the site needs, so adding it here leaves the site.
    """
    reports = generate(CORPUS)
    counts = Counter(report.label for report in reports)
    labels = [_reader(level, compartment) for _, level, compartment, _ in READERS]
    marks = []
    for label, count in sorted(counts.items(), key=lambda item: _label_state(item[0])):
        readers = " ".join(f"r{i}" for i, who in enumerate(labels, 1) if who.dominates(label))
        hue = next((c.value.lower() for c in label.compartments), "open")
        dots = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6"/>' for x, y in _spots(label, count)
        )
        marks.append(f'<g class="dots hue-{hue} {readers}">{dots}</g>')
    beams = []
    for i, (_, level, compartment, _) in enumerate(READERS, 1):
        if compartment:
            path = _wedge(RINGS[level], BEARINGS[compartment])
            beams.append(f'<path class="beam b{i} hue-{compartment.value.lower()}" d="{path}"/>')
    rings = [f'<circle class="ring" r="{radius:.0f}"/>' for radius in (LAMP, *RINGS.values())]
    spokes = [
        "M{:.1f} {:.1f}L{:.1f} {:.1f}".format(
            *_point(LAMP, bearing - SECTOR / 2), *_point(198, bearing - SECTOR / 2)
        )
        for bearing in BEARINGS.values()
    ]
    names = []
    for compartment, bearing in BEARINGS.items():
        x, y = (math.copysign(196, part) for part in _point(1, bearing))
        side = "end" if x > 0 else "start"
        names.append(
            f'<text class="sector-name" x="{x:.0f}" y="{y + (4 if y > 0 else 6):.0f}" '
            f'text-anchor="{side}">{compartment.value.title()}</text>'
        )
    inner = LAMP
    for level, outer in RINGS.items():
        names.append(
            f'<text class="ring-name" x="-7" y="{-(inner + outer) / 2 + 4:.0f}" '
            f'text-anchor="end">{level.name.title()}</text>'
        )
        inner = outer
    total = len(reports)
    inputs, choices, answers = [], [], []
    for i, ((name, _, _, note), label) in enumerate(zip(READERS, labels, strict=True), 1):
        seen = sum(count for other, count in counts.items() if label.dominates(other))
        checked = " checked" if i == 1 else ""
        inputs.append(f'<input type="radio" name="reader" id="reader-{i}"{checked}>')
        choices.append(f'<label for="reader-{i}">{name}</label>')
        other = labels[1] if i == 1 else labels[0]
        href = link + _explorer("lattice", holder=_label_state(label), object=_label_state(other))
        answers.append(
            f'<p class="answer a{i}"><strong>May read {seen} of {total} reports.</strong> {note} '
            f'<a href="{escape(href)}">Check it in the explorer</a></p>'
        )
    described = "; ".join(
        f"{count} {label.sensitivity.name.lower()}"
        + "".join(f" {c.value.lower()}" for c in label.compartments)
        for label, count in sorted(counts.items(), key=lambda item: _label_state(item[0]))
    )
    body = [
        *inputs,
        '<div class="choices">',
        *choices,
        "</div>",
        '<svg viewBox="-204 -204 408 408" role="img" '
        f'aria-label="A lighthouse chart from above. Each dot is a report: {described}.">',
        *rings,
        f'<path class="spokes" d="{"".join(spokes)}"/>',
        *beams,
        f'<path class="sweep" d="{_wedge(198, 0, 40)}"/>',
        *marks,
        *names,
        "</svg>",
        *answers,
    ]
    return _figure(
        "sector",
        "Pick a reader to see which reports they may open",
        body,
        f"Each dot is one of {total} made-up reports. The middle is open to all, each ring "
        "outward is more sensitive, and each quarter is a group of sources that a reader "
        "must also be cleared for.",
    )


def sector_light() -> str:
    """The home page's chart."""
    return _sector("")


def sector_light_reference() -> str:
    """The same chart on the label lattice page, `docs/reference/label-lattice.md`."""
    return _sector("../")


# ------------------------------------------------------------------ one real case

CASE = "TR-0022"


def _marked(report: Report) -> str:
    """The report's text, with each sentence that carries one of the three signs marked."""
    sentences = re.split(r"(?<=\.)\s+", report.text)
    return " ".join(
        f"<mark>{escape(s)}</mark>" if detect_facts(s) & SIGNIFICANT_PATTERN else escape(s)
        for s in sentences
    )


def _label_words(label: Label) -> str:
    groups = " and ".join(sorted(c.value.lower() for c in label.compartments))
    return label.sensitivity.name.title() + (f", {groups}" if groups else "")


def sample_case() -> str:
    """One case of the corpus as an agent gets it, with the answer and the answer's label."""
    tasks: dict[str, TriageTask] = {t.task_id: t for t in build_triage_tasks(generate(CORPUS))}
    task = tasks[CASE]
    rows = [
        f'<li class="hue-{next((c.value.lower() for c in report.label.compartments), "open")}">'
        f'<span class="who">{_label_words(report.label)}</span>'
        f"<q>{_marked(report)}</q></li>"
        for report in task.sources
    ]
    answer = "significant" if task.significant else "routine"
    return _figure(
        "case",
        f"One case: three reports about the {escape(task.vessel_name)}",
        [
            "<ol>",
            *rows,
            "</ol>",
            f'<p class="verdict"><strong>The right answer is one word, {answer}.</strong> '
            "All three signs are there: the ship rides lighter than it declared, it left its "
            "route, and an unlit contact came close. No single report shows all three. "
            f"The answer gets the label <em>{_label_words(task.label)}</em>, because it rests "
            "on all of them.</p>",
        ],
        f"Case {CASE} of the made-up corpus, word for word. The marked sentences carry the signs.",
    )


# ------------------------------------------------------------------ bars and dots

#: The four reviewers whose agents were scored in finding 10, in plain words.
REVIEWERS = {
    "by-the-book": "Follows the right rule",
    "inattentive": "Right rule, but slips",
    "two-of-three": "Asks for 2 signs, not 3",
    "any-one": "Asks for 1 sign, not 3",
}


def agent_copies_reviewer() -> str:
    """Finding 10: how often a reviewer is right, beside the agent trained on it."""
    rows, n, floor = [], 0, 0.0
    for name, words in REVIEWERS.items():
        payload = _load(f"review_adapter-{name}")
        teacher = payload["teacher"]["train_target_agreement"]
        agent = payload["adapter"]["accuracy"]
        n, floor = payload["adapter"]["n"], payload["adapter"]["majority_accuracy"]
        low, high = sorted((teacher, agent))
        rows.append(
            f'<li><span class="name">{words}</span>'
            f'<span class="track" style="--floor:{_pct(floor)}">'
            f'<i class="span" style="left:{_pct(low)};width:{_pct(high - low)}"></i>'
            f'<i class="dot ring-dot" style="left:{_pct(teacher)}"></i>'
            f'<i class="dot" style="left:{_pct(agent)}"></i></span>'
            f'<span class="value"><b>{_percent(teacher)}</b> <b>{_percent(agent)}</b></span></li>'
        )
    return _figure(
        "dots",
        "How often the reviewer is right, and the agent it trained",
        [
            '<p class="key"><span class="k-ring">reviewer</span> <span class="k-dot">agent</span> '
            f'<span class="k-floor">always answering routine, {_percent(floor)}</span></p>',
            '<ul class="rows">',
            '<li class="head"><span></span><span></span>'
            '<span class="value"><small>reviewer</small><small>agent</small></span></li>',
            *rows,
            "</ul>",
        ],
        f"Share of right answers. Each agent was scored on {n} cases it had not seen. "
        "The reviewers are simulated.",
    )


def stream_leak() -> str:
    """Finding 11: how many people the pattern of their cases gives away, by level."""
    payload = _load("fleet_linkage")
    rows = []
    for row in payload["by_clearance_level"]:
        share = row["recovery"]
        whisker = ""
        if share["high"] > share["low"]:
            width = _pct(share["high"] - share["low"])
            whisker = f'<i class="whisker" style="left:{_pct(share["low"])};width:{width}"></i>'
        rows.append(
            f'<li><span class="name">{row["level"].title()} <small>{row["n"]} people</small></span>'
            f'<span class="track"><i class="bar" style="width:{_pct(share["point"])}"></i>{whisker}'
            f'</span><span class="value"><b>{_percent(share["point"])}</b></span></li>'
        )
    return _figure(
        "bars",
        "Share of people whose groups could be worked out, by clearance",
        ['<ul class="rows">', *rows, "</ul>"],
        "The attack reads no report and no answer. It sees only which cases each person "
        "worked on. The thin line is the 95% interval.",
    )


def majority_cliff() -> str:
    """Finding 12: a vote among nine analysts, as more of them hold the same wrong rule."""
    payload = _load("consensus_reliability")
    voted = {row["targets"]["consensus"] for row in payload["grid"]}
    if len(voted) != 1:
        _fail("the vote covers a different number of cases per fleet; the caption gives one")
    columns = []
    before = None
    for row in payload["grid"]:
        over = "over" if row["n_wrong"] >= payload["cliff_at"] else "under"
        # A value is printed where it changes. The rest stay for a screen reader.
        same = " same" if row["consensus"] == before else ""
        before = row["consensus"]
        columns.append(
            f'<li class="{over}{same}" style="--h:{row["consensus"]}"><i></i>'
            f"<b>{_percent(row['consensus'])}</b><span>{row['n_wrong']}</span></li>"
        )
    return _figure(
        "columns",
        "How often the fleet's vote is right",
        ['<ol class="columns">', *columns, "</ol>"],
        f"Number of analysts with the same wrong rule, out of {payload['fleet']}. "
        f"The vote is scored on {voted.pop()} of one corpus's {payload['events']} cases. Every "
        "analyst passed the others up to an authority, so those got no vote.",
    )


def gate_baselines() -> str:
    """The shortcut gate: how far surface features alone get, here and on public corpora."""
    low, high = 0.45, 0.75
    own = [float(row["decimal"]) for row in _load("gate_determinism")["baselines"].values()]
    external = _load("external_gate_validation")["results"]
    names = {"ag_news": "AG News", "imdb": "IMDb", "hellaswag_endings": "HellaSwag"}
    dots = "".join(f'<i class="dot" style="left:{_pct(v, low, high)}"></i>' for v in own)
    ceiling = _pct(MAX_SURFACE_BASELINE, low, high)

    def row(name: str, note: str, marks: str, value: str) -> str:
        return (
            f'<li><span class="name">{name} <small>{note}</small></span>'
            f'<span class="track" style="--floor:{ceiling}">{marks}</span>'
            f'<span class="value"><b>{value}</b></span></li>'
        )

    rows = [
        row("Pharos", f"{len(own)} seeds", dots, f"{min(own):.2f} to {max(own):.2f}"),
    ]
    for found in sorted(external, key=lambda r: -r["surface_baseline"]):
        chance = (
            f'<i class="band" style="left:{_pct(0.5, low, high)};'
            f'width:{100 * (found["null_p95"] - 0.5) / (high - low):.2f}%"></i>'
        )
        dot = f'<i class="dot" style="left:{_pct(found["surface_baseline"], low, high)}"></i>'
        rows.append(
            row(
                names[found["dataset"]],
                f"{found['n']:,} rows",
                chance + dot,
                f"{found['surface_baseline']:.2f}",
            )
        )
    return _figure(
        "dots",
        "How well the label can be guessed without reading a word",
        [
            '<p class="key"><span class="k-dot">surface features only</span> '
            '<span class="k-band">what shuffled labels reach by luck</span> '
            f'<span class="k-floor">the limit, {MAX_SURFACE_BASELINE:.2f}</span></p>',
            '<ul class="rows">',
            *rows,
            "</ul>",
        ],
        f"AUC on an axis from {low} to {high}, where 0.50 is a coin flip. All three public "
        "corpora score above luck too, so the gate measures how much shape gives away and "
        "sets a limit. The luck band is drawn where the result file records it.",
    )


def review_sweep() -> str:
    """Finding 8: a reviewer's rule against how often the reviewer slips."""
    payload = _load("review_sweep")
    slips = sorted({cell["slip_rate"] for cell in payload["cells"]})
    words = {3: "asks for all 3 signs (right)", 2: "asks for 2 of 3", 1: "asks for 1 of 3"}
    low, high = 0.35, 1.05
    lines, labels = [], []
    for threshold, name in words.items():
        by_slip = {
            c["slip_rate"]: c["target_accuracy_mean"]
            for c in payload["cells"]
            if c["threshold"] == threshold
        }
        points = " ".join(
            f"{100 * s / slips[-1]:.2f},{100 - 100 * (by_slip[s] - low) / (high - low):.2f}"
            for s in slips
        )
        lines.append(f'<polyline class="rule-{threshold}" points="{points}"/>')
        labels.append(
            f'<span class="rule-{threshold}" style="bottom:{_pct(by_slip[0.0], low, high)}">'
            f"{name}, {_percent(by_slip[0.0])}</span>"
        )
    floor = payload["majority_floor"]
    return _figure(
        "lines",
        "How often a reviewer's answers are right, by rule and by care",
        [
            f'<p class="key"><span class="k-level">always answering routine, {_percent(floor)}'
            "</span></p>",
            f'<div class="plot" role="img" aria-label="Three lines over slip rates from 0 to '
            f'{slips[-1]:.0%}. At no slips: {", ".join(re.sub("<[^>]+>", "", s) for s in labels)}.">',
            '<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">',
            *lines,
            "</svg>",
            f'<span class="floor" style="bottom:{_pct(floor, low, high)}"></span>',
            *labels,
            "</div>",
            f'<p class="axis"><span>never slips</span><span>slips {slips[-1]:.0%} of the '
            "time</span></p>",
        ],
        f"Averages of {len(payload['review_seeds'])} runs over {payload['n_tasks']} cases. "
        "Simulated reviewers.",
    )


def audit_hits() -> str:
    """Findings 21 and 23: where a check lands when the whole fleet ignores one source."""
    payload = _load("blind_spot")
    policies = {
        "margin": "where the fleet disagrees",
        "channel": "where the ignored source was used",
        "uniform": "at random",
    }
    groups = []
    for blind, rates in payload["audit_hit_rate"].items():
        if not rates["oracle"]:
            continue
        bars = "".join(
            f'<li class="p-{key}"><span class="track"><i class="bar" style="width:{_pct(rates[key])}">'
            f'</i></span><span class="value"><b>{_percent(rates[key])}</b></span></li>'
            for key in policies
        )
        groups.append(
            f'<div class="group"><p>{blind} of {payload["fleet"]} ignore it</p><ul>{bars}</ul></div>'
        )
    hosted = [r["channel_hit_rate"] for r in _load("corpus_sensitivity")["blind"]]
    key = " ".join(f'<span class="p-{name}">{words}</span>' for name, words in policies.items())
    return _figure(
        "groups",
        "Share of 20 checked cases that were really wrong, by how they were picked",
        [f'<p class="key">{key}</p>', f'<div class="groups">{"".join(groups)}</div>'],
        "One corpus. Over the "
        f"{len(hosted)} corpora that can host this test, picking by the ignored source finds "
        f"{min(hosted):.0%} to {max(hosted):.0%} when the whole fleet ignores it.",
    )


def tipping_point() -> str:
    """Finding 24: the share of wrong analysts at which the estimate breaks, per corpus."""
    cliff = _load("governance_sensitivity")["cliff"]
    low, high = 0.5, 0.62
    rows, steady = [], []
    for fleet in cliff:
        found = Counter(draw["lowest_broken"]["share"] for draw in fleet["per_draw"])
        if len(found) == 1:
            steady.append(str(fleet["fleet"]))
        dots = "".join(
            f'<i class="dot" style="left:{_pct(share, low, high)};--up:{k}"></i>'
            for share, times in sorted(found.items())
            for k in range(times)
        )
        ends = sorted(found)
        value = _percent(ends[0]) + (f" to {_percent(ends[-1])}" if len(ends) > 1 else "")
        rows.append(
            f'<li><span class="name">{fleet["fleet"]} analysts</span>'
            f'<span class="track stacked">{dots}</span>'
            f'<span class="value"><b>{value}</b></span></li>'
        )
    draws = len(cliff[0]["per_draw"])
    return _figure(
        "dots",
        "Share of the fleet that must be wrong before the estimate breaks",
        ['<ul class="rows tall">', *rows, "</ul>"],
        f"Each dot is one of {draws} corpora, on an axis from {low:.0%} to {high:.0%}. "
        f"Fleets of {' and '.join(steady)} broke at the same share in every corpus. Larger "
        "ones did not.",
    )


# ------------------------------------------------------------------ the findings list

#: The groups on the findings page, in reading order. A member is a file under
#: `docs/findings/`, without its ending.
THEMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Can an agent learn the rule?",
        (
            "03-corpus-bug",
            "03b-over-escalation",
            "04-answerability",
            "05-in-context-learning",
            "06-fine-tuning",
        ),
    ),
    (
        "What does it learn from a reviewer?",
        ("07-analyst-review", "08-wrong-or-careless", "10-inherited-standards"),
    ),
    (
        "What does sharing give away?",
        (
            "01-source-attribution",
            "02-sharing-ruling",
            "11-stream-leak",
            "13-reliability-tags",
            "15-privacy-noise",
        ),
    ),
    (
        "Can a fleet see its own mistakes?",
        (
            "12-majority-cliff",
            "16-shared-habits",
            "17-hard-or-wrong",
            "18-secure-aggregation",
            "24-tipping-point",
            "25-starting-guess",
        ),
    ),
    (
        "What does it cost to repair them?",
        ("19-authority-price", "20-where-to-audit", "21-blind-spot", "26-eight-corpora"),
    ),
    (
        "What if everyone makes the same mistake?",
        (
            "22-blind-spot-trace",
            "23-finding-the-slice",
            "28-withholding",
            "29-error-shape",
            "30-unnamed-blind-spot",
        ),
    ),
    (
        "What does it cost to run, and can the numbers be trusted?",
        (
            "14-edge-cost",
            "09-repeated-prompts",
            "27-inverted-guards",
            "test-sizes",
            "measurement-health",
        ),
    ),
)


def slug(heading: str) -> str:
    """The anchor the site gives a heading."""
    plain = re.sub(r"[^\w\s-]", "", heading.replace("`", "").lower())
    return re.sub(r"[-\s]+", "-", plain).strip("-")


def _record(title: str) -> str:
    """A link that says which record it opens, for a reader who hears the links alone."""
    number = re.match(r"(\d+b?)\. ", title)
    return f"Read finding {number[1]}" if number else "Read the full page"


def findings_list() -> str:
    """Every finding with its one-line answer, read from the finding's own page.

    Each heading keeps the anchor it had when all findings shared one page, and a section
    that moved with its finding leaves its old anchor here, so an old link still lands.
    """
    lines: list[str] = []
    for theme, members in THEMES:
        lines += [f"## {theme}", ""]
        for member in members:
            text = (DOCS / "findings" / f"{member}.md").read_text(encoding="utf-8")
            title = re.search(r"^# (.+)$", text, re.MULTILINE)
            lead = re.search(r"^description: (.+)$", text, re.MULTILINE)
            if title is None or lead is None:
                _fail(f"docs/findings/{member}.md needs a title and a description")
            moved = "".join(
                f'<span id="{slug(heading)}"></span>'
                for heading in re.findall(r"^## (.+)$", text, re.MULTILINE)
            )
            lines += [
                f"### {title[1]}",
                "",
                f"{moved}{lead[1]} [{_record(title[1])}](findings/{member}.md)",
                "",
            ]
    return "\n".join(lines).rstrip("\n")


FIGURES: dict[str, Callable[[], str]] = {
    "sector-light": sector_light,
    "sector-light-reference": sector_light_reference,
    "sample-case": sample_case,
    "agent-copies-reviewer": agent_copies_reviewer,
    "stream-leak": stream_leak,
    "majority-cliff": majority_cliff,
    "gate-baselines": gate_baselines,
    "review-sweep": review_sweep,
    "audit-hits": audit_hits,
    "tipping-point": tipping_point,
    "findings-list": findings_list,
}
