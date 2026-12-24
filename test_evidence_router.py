"""Pure Python checks for the optional second search and arithmetic guards."""

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from evidence_router import choose, expand, parse, required, route, threshold_sum
from report_verify import verify


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.docs = {
            "0-1-1": "Table 0 shows Net sales of 2023 is 125 .",
            "0-1-2": "Table 0 shows Net sales of 2022 is 100 .",
        }
        self.question = "What was the percentage change in net sales from 2022 to 2023?"

    def test_fill_missing_period_and_fix_direction(self):
        self.docs.update({f"p{i}": "Revenue overview for 2023." for i in range(50)})
        ranked = ["0-1-1"] + [f"p{i}" for i in range(39)]
        cells = parse(self.docs)
        additional = expand(self.question, self.docs, ranked, cells)
        self.assertIn("0-1-2", additional)
        keys, priority, kind = route(
            self.question, self.docs, ranked + additional, cells
        )
        self.assertEqual(priority, ["0-1-2", "0-1-1"])
        self.assertLessEqual(len(keys), 8)
        program, result, changed = choose(
            "subtract(100, 125), divide(#0, 125)",
            {k: self.docs[k] for k in keys},
            priority,
            cells,
            kind,
        )
        self.assertTrue(changed)
        self.assertEqual(result["value"], 0.25)
        self.assertEqual(verify(program, self.docs)["value"], 0.25)

    def test_reject_ambiguous_override(self):
        self.docs["p9"] = "The firm sold 125 units in July."
        cells = parse(self.docs)
        _, result, changed = choose(
            "add(125, 100)", self.docs, ["0-1-2", "0-1-1"], cells, "change"
        )
        self.assertFalse(changed)
        self.assertIn("ambiguous_source", result["flags"])
        self.assertIn("check_operation", result["flags"])

    def test_cross_table_is_not_a_pair(self):
        self.docs["2-1-2"] = self.docs.pop("0-1-2").replace("Table 0", "Table 2")
        cells = parse(self.docs)
        self.assertFalse(route(self.question, self.docs, list(self.docs), cells)[1])

    def test_projection_does_not_use_future_values(self):
        q = "What will net sales reach in 2024 if they grow at their current rate?"
        self.assertEqual(required(q), ("forecast", [2022, 2023]))
        cells = parse(self.docs)
        _, keys, kind = route(q, self.docs, list(self.docs), cells)
        _, result, changed = choose("", self.docs, keys, cells, kind)
        self.assertTrue(changed)
        self.assertEqual(result["value"], 156.25)

    def test_conditional_columns(self):
        docs = {
            f"0-{i}-1": f"Table 0 shows Branch {i} of 2012 Sales is {amount} ."
            for i, amount in enumerate((12, 13, 7, 5))
        }
        q = "What is the total amount of Sales greater than 7 in 2012?"
        self.assertEqual(threshold_sum(q, parse(docs)), ["0-0-1", "0-1-1"])
        docs["0-4-1"] = "Table 0 shows Total of 2012 Sales is 37 ."
        self.assertEqual(threshold_sum(q, parse(docs)), [])

    def test_source_exclusion(self):
        self.assertFalse(
            expand(self.question, self.docs, list(self.docs), parse(self.docs))
        )
        cells = parse(self.docs)
        _, result, changed = choose(
            "add(125, 99)",
            {"0-1-1": self.docs["0-1-1"]},
            ["0-1-2", "0-1-1"],
            cells,
            "change",
        )
        self.assertFalse(changed)
        self.assertIn("unmatched_amount", result["flags"])


class ArchiveTests(unittest.TestCase):
    def test_archive(self):
        root = Path(__file__).parent
        directory = root / "report-evaluation" / "evidence-followup"

        def read(name):
            return json.loads((directory / f"{name}.json").read_bytes())

        config = read("config")
        rows = read("predictions")
        frozen = read("cohort")["rows"]
        for key in ("id", "family", "prior_material"):
            self.assertEqual([x[key] for x in rows], [x[key] for x in frozen])
        self.assertEqual(len(rows), len({x["id"] for x in rows}))
        self.assertEqual(len(rows), len({x["context"] for x in frozen}))
        previous = json.loads((directory.parent / "split.json").read_bytes())
        self.assertFalse(
            {x["id"] for x in rows}.intersection(
                set().union(*(previous[k] for k in ("train", "validation", "test")))
            )
        )
        self.assertEqual(len(rows), config["n"])
        for name, digest in config["source"].items():
            code = (root / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(code).hexdigest(), digest, name)
        summary = read("summary")
        self.assertEqual(set(summary["by_family"]), {r["family"] for r in rows})
        subsets = [
            (summary["all"], rows),
            (
                summary["no_earlier_fingerprints"],
                [r for r in rows if not r["prior_material"]],
            ),
        ]
        subsets.extend(
            (result, [r for r in rows if r["family"] == family])
            for family, result in summary["by_family"].items()
        )
        for result, subset in subsets:
            self.assertEqual(result["n"], len(subset))
            pairs = Counter(
                (r["original"]["correct"], r["bundles"]["correct"]) for r in subset
            )
            self.assertEqual(result["gains"], pairs[False, True])
            self.assertEqual(result["losses"], pairs[True, False])
            for key, field in (
                ("changed", "changed"),
                ("second_search", "expanded"),
                ("beyond_40", "new"),
            ):
                self.assertEqual(
                    result[key], sum(bool(r["bundles"][field]) for r in subset)
                )
            for arm in config["arms"]:
                self.assertEqual(
                    result[arm]["breakdown"], Counter(x[arm]["status"] for x in subset)
                )
                for metric, count in result[arm]["counts"].items():
                    self.assertEqual(count, sum(x[arm][metric] for x in subset))
                for x in subset:
                    y = x[arm]
                    self.assertGreater(y["ms"], 0)
                    self.assertGreater(len(y["sources"]), 0)
                    self.assertLessEqual(len(y["sources"]), 8)
                    self.assertEqual(len(y["sources"]), len(set(y["sources"])))
                    self.assertEqual(verify(y["program"], {})["value"], y["value"])
                    self.assertEqual(y["status"] == "correct", y["correct"])
                    self.assertFalse(y["formula"] and not y["correct"])
                times = sorted(x[arm]["ms"] for x in subset)
                for percentile in (50, 95, 99):
                    rank = (len(times) - 1) * percentile / 100
                    i = int(rank)
                    j = min(i + 1, len(times) - 1)
                    value = times[i] + (times[j] - times[i]) * (rank - i)
                    self.assertAlmostEqual(
                        value, result[arm]["ms"][str(percentile)], delta=0.0051
                    )


if __name__ == "__main__":
    unittest.main()
