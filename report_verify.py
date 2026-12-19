"""Strict execution, literal provenance and a review policy, without gold answers."""

import math
import operator
import re

OPS = {
    "add": operator.add,
    "subtract": operator.sub,
    "divide": operator.truediv,
    "multiply": operator.mul,
}
CONSTANTS = {
    f"const_{k}": float(k)
    for k in [0, *range(1, 11), 100, 1000, 10000, 100000, 1000000, 1000000000]
}
CONSTANTS["const_m1"] = -1.0
VALUE = r"-?(?:\d+(?:\.\d*)?|\.\d+)%?"
ARG = rf"(?:#\d+|const_(?:m1|\d+)|{VALUE})"
STEP = re.compile(rf"(add|subtract|multiply|divide)\(\s*({ARG})\s*,\s*({ARG})\s*\)")


def number(text):
    return float(text[:-1]) / 100 if text.endswith("%") else float(text)


def numbers(line):
    line = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", line.replace("−", "-"))
    line = re.sub(r"\(\s*\$?([\d.]+)\s*\)", r"-\1", line)
    return {number(n) for n in re.findall(VALUE, line)}


def verify(program, docs):
    """Accept only four binary operations. A matching amount does not establish relevance."""
    invalid = dict(value=None, steps=[], citations={}, flags=["invalid"])
    if not program or len(program) > 1500:
        return invalid
    available = {
        k: numbers(v[:900] if k.startswith("p") else v[:900].rsplit(" is ", 1)[-1])
        for k, v in docs.items()
    }
    results, citations = [], {}
    flags = set()
    used = set()

    def resolve(arg):
        if arg.startswith("#"):
            i = int(arg[1:])
            used.add(i)
            return results[i]
        if arg.startswith("const_"):
            return CONSTANTS[arg]
        value = number(arg)
        citations[arg] = [k for k, values in available.items() if value in values]
        if not citations[arg]:
            flags.add("unmatched_amount")
        if len(citations[arg]) > 1:
            flags.add("ambiguous_source")
        return value

    try:
        for term in re.split(r"(?<=\)),\s*", program.strip()):
            step = STEP.fullmatch(term)
            if not step or len(results) >= 24:
                return invalid
            op, a, b = step.groups()
            result = OPS[op](resolve(a), resolve(b))
            if not math.isfinite(result):
                return invalid
            results.append(result)
    except (ValueError, IndexError, KeyError, ArithmeticError):
        return invalid
    if used != set(range(len(results) - 1)):
        flags.add("unused_step")
    if not citations:
        flags.add("no_report_amount")
    return dict(
        value=round(results[-1], 5), steps=results, citations=citations, flags=sorted(flags)
    )


def review(trace, scores, minimum):
    if trace["flags"]:
        return True
    return any(scores[ids[0]] < minimum for ids in trace["citations"].values())
