from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_eval.py"
SPEC = importlib.util.spec_from_file_location("summarize_eval", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class SummarizeEvalTests(unittest.TestCase):
    def test_summary_counts_binary_scores(self):
        result = MODULE.summarize([0.0, 1.0, 1.0, 0.0], seed=3, bootstrap_samples=100)
        self.assertEqual(result["examples"], 4)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["zero_score"], 2)
        self.assertEqual(result["mean_score"], 0.5)
        self.assertLessEqual(result["bootstrap_95_ci"][0], 0.5)
        self.assertGreaterEqual(result["bootstrap_95_ci"][1], 0.5)


if __name__ == "__main__":
    unittest.main()
