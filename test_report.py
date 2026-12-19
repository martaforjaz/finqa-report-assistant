"""Local contract tests. No model downloads, network or GPU."""

import json
import unittest
from pathlib import Path

from report_verify import review, verify

OUT = Path(__file__).resolve().parent / "report-evaluation"


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.docs = {
            "0-2-2": "Table 0 shows revenue of March 2024 is $1,250 .",
            "0-2-1": "Table 0 shows revenue of March 2023 is $1,000 .",
            "p0": "Operating margin stood at 15%.",
        }

    def test_trace(self):
        result = verify("subtract(1250, 1000), divide(#0, 1000)", self.docs)
        self.assertEqual(result["steps"], [250.0, 0.25])
        self.assertEqual(result["citations"], {"1250": ["0-2-2"], "1000": ["0-2-1"]})
        self.assertFalse(review(result, {"0-2-2": 0.9, "0-2-1": 0.7}, 0.6))
        self.assertTrue(review(result, {"0-2-2": 0.9, "0-2-1": 0.7}, 0.8))
        self.assertEqual(verify("multiply(1000, 15%)", self.docs)["value"], 150.0)

    def test_wrong_column_not_a_source(self):
        result = verify("subtract(2024, 1000)", self.docs)
        self.assertIn("unmatched_amount", result["flags"])
        self.assertTrue(review(result, {}, 0))

    def test_negative_and_duplicate(self):
        docs = dict(self.docs, p1="Also reported ($3,250) and $1,250.")
        result = verify("add(-3250, 1250)", docs)
        self.assertEqual(result["value"], -2000)
        self.assertEqual(result["citations"]["-3250"], ["p1"])
        self.assertIn("ambiguous_source", result["flags"])

    def test_invalid_programs(self):
        for invalid in [
            None,
            "",
            "add(1,2) trailing",
            "add(1,2), divide(#1, 1)",
            "divide(1,0)",
            "subtract(-1, nan)",
            "open('a')",
            "add(const_99, 2)",
            "exp(10, 50)",
            "multiply(2, #0)",
        ]:
            with self.subTest(program=invalid):
                self.assertIsNone(verify(invalid, self.docs)["value"])

    def test_dead_computation(self):
        trace = verify("add(1250,1000), subtract(1250,1000)", self.docs)
        self.assertIn("unused_step", trace["flags"])


class TestPublicRecords(unittest.TestCase):
    def setUp(self):
        self.split = json.loads((OUT / "split.json").read_bytes())

    def test_split(self):
        ids = sum((self.split[k] for k in ("test", "validation", "train")), [])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(self.split["test"]), 500)
        self.assertEqual(len({v["context"] for v in self.split["metadata"].values()}), 580)
        self.assertEqual(
            set(self.split["metadata"]), set(self.split["test"] + self.split["validation"])
        )

    def test_train(self):
        path = OUT / "training.json"
        if not path.exists():
            self.skipTest("Run supervised training first")
        train = json.loads(path.read_bytes())["training_ids"]
        self.assertEqual(len(train), len(set(train)))
        self.assertTrue(set(train) <= set(self.split["train"]))

    def test_recompute_totals(self):
        if not (OUT / "test-metrics.json").exists():
            self.skipTest("Run both audits first")
        for part in ("validation", "test"):
            metrics = json.loads((OUT / f"{part}-metrics.json").read_bytes())
            rows = [
                json.loads(line)
                for line in (OUT / f"{part}-predictions.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["id"] for r in rows], self.split[part])
            for name, m in metrics["metrics"].items():
                arm = [r["arms"][name] for r in rows]
                self.assertEqual(sum(r["correct"] for r in arm), m["answers"])
                self.assertEqual(sum(r["formula"] for r in arm), m["formulas"])
                self.assertEqual(
                    sum(r["grounded"] for r in arm), m["formulas_with_unique_gold_sources"]
                )
                self.assertEqual(len(arm), sum(m["outcomes"].values()))
                for r in arm:
                    self.assertTrue(r["correct"] or not r["formula"])
                    self.assertTrue(r["formula"] or not r["grounded"])
                    self.assertTrue(
                        all(set(s) <= set(r["sources"]) for s in r["citations"].values())
                    )
                    if "oracle" not in name:
                        self.assertLessEqual(len(r["sources"]), 8)
            self.assertTrue(
                all(
                    r["arms"]["public-combined"]["sources"]
                    == r["arms"]["tuned-combined"]["sources"]
                    for r in rows
                )
            )
            kept = [
                r["arms"]["tuned-combined"]
                for r in rows
                if not r["arms"]["tuned-combined"]["review"]
            ]
            self.assertEqual(metrics["screening"]["retained"]["n"], len(kept))
            self.assertEqual(
                metrics["screening"]["retained"]["answers"], sum(r["correct"] for r in kept)
            )


if __name__ == "__main__":
    unittest.main()
