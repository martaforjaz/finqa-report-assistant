"""Select groups of source cells and verify the proposed calculation without labels."""

import re
from collections import defaultdict
from dataclasses import dataclass

from report_structure import anchored
from report_verify import STEP, numbers, verify

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
FORECAST = re.compile(
    r"\b(?:will|would|expected|projected)\b.*\b(?:grow|rate|reach|develops|increase)\b|\bsame (?:growth|increasing) rate\b"
)
CHANGE = re.compile(
    r"percentage (?:\w+ )?(?:change|increase|growth|decrease|decline)|percent (?:increase|change|decrease)|(?:growth|growing|increasing) rate|rate of (?:increase|change|growth)"
)
TOTAL = re.compile(r"\b(?:sum|total amount) of (.+?)(?:\?|$)")
EXCLUDE = re.compile(
    r"\b(?:ratio|proportion|difference|average|exceed|smaller|larger|less|greater|higher|lower|highest|largest|lowest|where|whose|except|per|than|positive|negative|excluding|between|range|if)\b"
)
CELL = re.compile(r"Table \d+ shows (.+) is (.+)", re.IGNORECASE)


def terms(text):
    return " ".join(re.findall(r"[a-z]+|\d+", text.lower()))


def contains(phrase, label):
    return " " + label + " " in " " + phrase + " "


@dataclass(frozen=True)
class Cell:
    key: str
    label: str
    amount: str
    year: int | None
    group: tuple


def parse(docs):
    cells = {}
    for k, text in docs.items():
        if k.startswith("p"):
            continue
        match = CELL.fullmatch(text.strip())
        if not match:
            continue
        label, value = match.groups()
        vals = numbers(value)
        if len(vals) != 1 or "%" in value:
            continue
        value = next(iter(vals))
        dates = set(YEAR.findall(label))
        year = int(next(iter(dates))) if len(dates) == 1 else None
        cells[k] = Cell(
            k,
            terms(label),
            str(int(value)) if value.is_integer() else str(value),
            year,
            (k.split("-")[0], terms(YEAR.sub("", label))),
        )
    return cells


def required(question):
    q = question.lower()
    dates = sorted({int(y) for y in YEAR.findall(q)})
    if (
        dates
        and FORECAST.search(q)
        and ("rate" in q or "grow" in q)
        and (len(dates) == 1 or len(dates) == 2 and dates[-1] == dates[-2] + 1)
    ):
        return "forecast", [dates[-1] - 2, dates[-1] - 1]
    if CHANGE.search(q) and len(dates) in (1, 2):
        return "change", [dates[-1] - 1, dates[-1]] if len(dates) == 1 else dates
    if TOTAL.search(q) and not EXCLUDE.search(q):
        return "sum", dates
    return "unknown", dates


def threshold_sum(question, cells):
    """Find explicitly bounded values in one clearly named column, preserving signs."""
    m = re.search(
        r"(?:sum|total amount|total value) of (?:all )?(.*?)(?: that are | which are | )?"
        r"(greater|larger|higher|less|lower|smaller) than (-?[\d.]+) in ([^?(]+)",
        question.lower().replace(",", ""),
    )
    if not m or re.search(
        r"ratio|proportion|years where|percentage|what fraction", question.lower()
    ):
        return []
    field, comparison, cutoff, context = m.groups()
    try:
        limit = float(cutoff)
    except ValueError:
        return []
    field = re.sub(r"^(?:the )?elements?$", "", field.strip())
    labels = [terms(k) for k in [field, context] if terms(k)]
    if not labels:
        return []
    columns = defaultdict(list)
    for x in cells.values():
        column = x.label.rsplit(" of ", 1)[-1]
        if all(contains(column, word) for word in labels):
            columns[x.group[0], column].append(x)
    if len(columns) != 1:
        return []
    values = next(iter(columns.values()))
    if any("total" in x.label.split(" of ")[0].split() for x in values):
        return []
    higher = comparison in ("greater", "larger", "higher")
    good = [
        x.key
        for x in values
        if (float(x.amount) > limit if higher else float(x.amount) < limit)
    ]
    return good if 2 <= len(good) <= 8 else []


def extremum(question, cells):
    """Select the year of the named extreme, then join to the preceding period."""
    q = question.lower()
    match = re.search(
        r"(?:year|years) with (?:the )?(lowest|highest|largest|most|least|smallest) "
        r"(?:amount of )?(.+?)(?:,? what|\?|$)",
        q,
    )
    target = re.search(
        r"(?:growth|growing|increasing) rate of (.+?)(?: in the year|\?|$)", q
    )
    if not (match and target):
        return [], []
    condition = terms(match[2].split(":")[-1])
    variable = terms(target[1].split(":")[-1])
    if not condition or not variable:
        return [], []
    options = []
    for (table, _), row in groups(cells).items():
        if len(row) < 2 or any(not c.year for c in row):
            continue
        if not all(c.label.startswith(condition + " of ") for c in row):
            continue
        maximize = match[1] in ("highest", "largest", "most")
        order = sorted(row, key=lambda c: float(c.amount), reverse=maximize)
        if float(order[0].amount) == float(order[1].amount):
            continue
        year = order[0].year
        lookup = [
            c
            for c in cells.values()
            if c.group[0] == table
            and c.label.startswith(variable + " of ")
            and c.year in (year - 1, year)
        ]
        if (
            len(lookup) == 2
            and len({c.year for c in lookup}) == 2
            and lookup[0].group == lookup[1].group
        ):
            options.append(
                (
                    [c.key for c in sorted(lookup, key=lambda x: x.year)],
                    [c.key for c in order],
                )
            )
    if len(options) == 1 and len(options[0][1]) <= 6:
        return options[0]
    return [], []


def groups(cells):
    by_group = defaultdict(list)
    for x in cells.values():
        by_group[x.group].append(x)
    return by_group


def precise_list(q, cells):
    """Resolve a list of explicit cell labels or same-year row names without fuzzy joins."""
    match = TOTAL.search(q.lower())
    if not match or not re.search(r"\band\b", match[1]):
        return []
    query = terms(match[1])
    labels = defaultdict(list)
    dates = set(YEAR.findall(query))
    for x in cells.values():
        name = x.label
        if not contains(query, name):
            if len(dates) != 1 or str(x.year) not in dates:
                continue
            name = re.sub(r" of (?:19|20)\d\d$", "", name)
            if not contains(query, name):
                continue
        if len(name) > 2:
            labels[name].append(x.key)
    leftover, selected = " " + query + " ", []
    for name in sorted(labels, key=len, reverse=True):
        if contains(leftover, name):
            if len(labels[name]) != 1:
                return []
            selected += labels[name]
            leftover = leftover.replace(" " + name + " ", " ", 1)
    if set(YEAR.sub("", leftover).split()) - {"and", "the", "for", "in", "of"}:
        return []
    return selected if 2 <= len(selected) <= 8 else []


def expand(question, docs, ranked, cells):
    """Search the full index again for missing time periods, sibling cells or named operands."""
    kind, dates = required(question)
    top = ranked[:8]
    found = {int(y) for k in top for y in YEAR.findall(docs[k].rsplit(" is ", 1)[0])}
    missing = set(dates) - found
    anchors = {cells[k].group for k in top[:4] if k in cells}
    pair, context = extremum(question, cells)
    expected = (
        precise_list(question, cells)
        if kind == "sum"
        else threshold_sum(question, cells) or (pair + context)
    )
    incomplete = kind in ("change", "forecast") and not any(
        set(dates)
        <= {cells[k].year for k in top if k in cells and cells[k].group == group}
        for group in anchors
    )
    if not missing and not incomplete and set(expected) <= set(top):
        return []
    query = set(terms(question).split())
    candidates = []
    for k, cell in cells.items():
        if k in top:
            continue
        overlap = query & set(cell.label.split())
        if not overlap and k not in expected:
            continue
        score = (
            20 * (k in expected)
            + 5 * (cell.group in anchors)
            + 4 * (cell.year in missing)
            + 2 * (cell.year in dates)
            + len(overlap) / max(len(set(cell.label.split())), 1)
        )
        candidates.append((-score, k))
    # Paragraph-only reports can also omit a year from the top eight.
    for k, text in docs.items():
        if (
            k.startswith("p")
            and k not in top
            and missing.intersection(map(int, YEAR.findall(text)))
        ):
            candidates.append(
                (-4 - len(query & set(terms(text).split())) / max(len(query), 1), k)
            )
    return [k for _, k in sorted(candidates)[:16]]


def route(question, docs, ranked, cells):
    """Rerank sets with the same source, metric, unit and required years."""
    kind, dates = required(question)
    head = anchored(docs, ranked, 2, 1)
    priority, context = extremum(question, cells)
    if priority:
        return list(dict.fromkeys(priority + context + head))[:8], priority, "change"
    bounded = threshold_sum(question, cells)
    if bounded:
        return list(dict.fromkeys(bounded + head))[:8], bounded, "sum"
    if kind == "sum":
        priority = precise_list(question, cells)
    if kind in ("change", "forecast") and not EXCLUDE.search(
        re.sub(r"\bif\b", "", question.lower())
    ):
        ranks = {k: i for i, k in enumerate(ranked)}
        query = set(terms(question).split())
        options = []
        for group, entries in groups(cells).items():
            slots = [
                [c for c in entries if c.year == y and c.key in ranks] for y in dates
            ]
            if not all(len(slot) == 1 for slot in slots):
                continue
            pair = [slot[0].key for slot in slots]
            positions = [ranks[k] for k in pair]
            label = set(group[1].split()) - {"of", "the", "for", "in", "and", "to"}
            overlap = len(query & label) / max(1, len(label))
            if min(positions) < 6 and overlap:
                score = sum(1 / (r + 2) for r in positions) + 0.45 * overlap
                options.append((score, pair))
        options.sort(reverse=True)
        if options:
            score, pair = options[0]
            if score > 0.75 and (len(options) == 1 or score - options[1][0] > 0.14):
                priority = pair
    if priority and not set(priority) <= set(ranked):
        priority = []
    selected = list(dict.fromkeys([*priority, *head]))[:8]
    return selected, priority, kind


def alternative(kind, priority, cells):
    if not priority:
        return None
    values = [cells[k].amount for k in priority]
    if kind == "sum":
        steps = [f"add({values[0]}, {values[1]})"]
        for v in values[2:]:
            steps.append(f"add(#{len(steps) - 1}, {v})")
        return ", ".join(steps)
    a, b = values
    if float(a) <= 0 or float(b) < 0:
        return None
    rate = f"subtract({b}, {a}), divide(#0, {a})"
    if kind == "forecast":
        return rate + f", add(const_1, #1), multiply({b}, #2)"
    return rate


def choose(program, evidence, priority, cells, kind):
    """Require a complete, cited bundle for any arithmetic correction. Preserve review flags."""
    trace = verify(program, evidence)
    ops = [match[1] for match in STEP.finditer(program or "")]
    suspect = (
        kind in ("forecast", "change")
        and "divide" not in ops
        or kind == "forecast"
        and "multiply" not in ops
        or kind == "sum"
        and bool(set(ops) - {"add", "subtract"})
    )
    candidate = alternative(kind, priority, cells)
    if candidate:
        alt = verify(candidate, evidence)
        linked = {k for ids in alt["citations"].values() for k in ids}
        if (
            not alt["flags"]
            and linked == set(priority)
            and (suspect or trace["value"] != alt["value"] or trace["flags"])
        ):
            return candidate, alt, True
    if suspect:
        trace["flags"].append("check_operation")
    return program, trace, False
