"""CPU-only invariants for retrieval, GPU stop handling and published benchmark summaries."""

import json
import math
import unittest
from pathlib import Path

from report_structure import anchored
from report_vocabulary import ids_for_programs, truncate_at_stop

OUT = Path(__file__).resolve().parent / "report-evaluation"
GPU = OUT / "gpu"


def read(path):
    return json.loads(path.read_bytes())


def percentile(values, q):
    ordered = sorted(values)
    index = (len(values) - 1) * q
    offset = index - int(index)
    return ordered[int(index)] * (1 - offset) + ordered[math.ceil(index)] * offset


class TestControls(unittest.TestCase):
    def test_stop_inside_readback(self):
        self.assertEqual(truncate_at_stop([10, 0, 101, 13], {0, 2}), ([10], True))
        self.assertEqual(truncate_at_stop([2, 1], {0, 2}), ([], True))
        self.assertEqual(truncate_at_stop([17, 18], {0, 2}), ([17, 18], False))

    def test_vocabulary(self):
        class Tiny:
            pad_token_id = 5
            eos_token_id = 6

            def get_vocab(self):
                return {
                    "Ġadd": 1,
                    "Ġ(0": 2,
                    "something": 3,
                    "ĊProgram": 4,
                    "#": 7,
                    "123": 8,
                    "Ġdivide": 9,
                }

        self.assertEqual(ids_for_programs(Tiny()), [1, 2, 4, 5, 6, 7, 8, 9])

    def test_anchor_budget_and_order(self):
        ranked = ["1-0-1", "1-0-2", "2-1-1", "p8", "p9", "p10", "p11", "p12"]
        docs = {key: "unrelated" for key in ranked}
        docs.update(p0="Heading", p1="## Table 1 ##", p2="Other", p3="## Table 2 ##")
        self.assertEqual(anchored(docs, ranked, 2, 1), ranked[:7] + ["p0"])
        self.assertEqual(anchored(docs, ranked, 3, 1), ranked)
        docs["p0"] = "## Table 0 ##"
        self.assertEqual(anchored(docs, ranked, 2, 1), ranked)

    def test_anchor_without_markers_is_identity(self):
        order = ["0-1-2", "0-1-3", "p4"]
        self.assertEqual(anchored({key: "x" for key in order}, order, 2, 1), order)


class TestGpuArchive(unittest.TestCase):
    def setUp(self):
        self.split = read(OUT / "split.json")

    def test_validation_selection(self):
        report = read(GPU / "selection.json")
        selected = max(report["validation"], key=lambda s: (s["complete"], s["mean_recall"]))
        self.assertEqual(report["chosen"], selected)
        self.assertEqual((selected["minimum"], selected["radius"]), (2, 1))
        baseline, chosen = read(GPU / "retrieval.json")
        self.assertEqual(chosen["minimum"], selected["minimum"])
        self.assertEqual(chosen["radius"], selected["radius"])
        self.assertEqual(baseline["minimum"], 0)

    def test_paired_online(self):
        run = read(GPU / "online.json")
        rows = run["requests"]
        selection = read(GPU / "online-initial-selection.json")
        self.assertEqual(selection["candidate"], run["candidate"])
        scores = selection["validation_summary"]
        eligible = [
            name
            for name in ("buffered", "projected")
            if scores[name]["correct"] >= scores["graph"]["correct"]
        ]
        self.assertEqual(min(eligible, key=lambda key: scores[key]["p50_ms"]), run["candidate"])
        self.assertEqual([r["id"] for r in rows], self.split["test"])
        self.assertIn(run["candidate"], ("projected", "buffered"))
        for row in rows:
            result = row[run["candidate"]]
            self.assertFalse(result["fallback"])
            self.assertTrue(1 <= result["readbacks"] <= 128 // run["metadata"]["chunk"])
        self.assertEqual(run["validation_ids"], self.split["validation"][1:13])
        if run["validation"]:
            self.assertEqual([r["id"] for r in run["validation"]], run["validation_ids"])
        for name, summary in run["summary"].items():
            ms = [r[name]["ms"] for r in rows]
            self.assertTrue(all(0 < t < math.inf for t in ms))
            self.assertAlmostEqual(percentile(ms, 0.5), summary["p50_ms"], delta=0.001)
            self.assertAlmostEqual(percentile(ms, 0.95), summary["p95_ms"], delta=0.001)
            self.assertEqual(sum(r[name]["correct"] for r in rows), summary["correct"])
            self.assertEqual(sum(r[name]["invalid"] for r in rows), summary["invalid"])
            self.assertEqual(
                sum(r[name]["correct"] and not r["graph"]["correct"] for r in rows),
                summary["gained"],
            )
            self.assertEqual(
                sum(r[name]["same_program"] for r in rows), summary["same_program_as_graph"]
            )
            self.assertEqual(
                summary["correct"] - run["summary"]["graph"]["correct"],
                summary["gained"] - summary["lost"],
            )


if __name__ == "__main__":
    unittest.main()
