from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "tutorial"
    / "labs"
    / "inspect_agenticqwen_data.py"
)
SPEC = importlib.util.spec_from_file_location("inspect_agenticqwen_data", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class TutorialDataLabTests(unittest.TestCase):
    def test_released_group_id_removes_variant_fingerprint(self):
        self.assertEqual(MODULE.released_group_id("source::abc123"), "source")
        self.assertEqual(MODULE.released_group_id("source"), "source")

    def test_expected_paths_are_parsed(self):
        value = (
            '{"normal_path":[{"tool_name":"lookup"},{"tool_name":"update"}],'
            '"hack_path":[{"tool_name":"unsafe"}]}'
        )
        normal, hack, normal_names, hack_names = MODULE.parse_expected_paths(value)
        self.assertEqual((normal, hack), (2, 1))
        self.assertEqual(normal_names, ["lookup", "update"])
        self.assertEqual(hack_names, ["unsafe"])

    def test_numeric_summary(self):
        result = MODULE.numeric_summary([1, 2, 3, 4])
        self.assertEqual(result["min"], 1)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(result["max"], 4)
        self.assertEqual(result["mean"], 2.5)


if __name__ == "__main__":
    unittest.main()
