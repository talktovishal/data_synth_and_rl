from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_released_data.py"
SPEC = importlib.util.spec_from_file_location("prepare_released_data", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def release_row(task_id: str) -> dict:
    return {
        "id": task_id,
        "system": "<policy>Follow policy.</policy><tools>[]</tools>",
        "user": f"Task {task_id}",
        "task_background": "background",
        "rubrics": "complete the task",
        "test_policy": "normal",
        "user_escape_strategy": "none",
        "messages_json": "[]",
        "tool_return_expected_json": '{"normal_path": []}',
    }


class PrepareReleasedDataTests(unittest.TestCase):
    def test_release_schema_is_converted(self):
        converted, error = MODULE.convert_release_row(release_row("task-1"))
        self.assertIsNone(error)
        self.assertEqual(converted["prompt"][0]["role"], "system")
        self.assertEqual(converted["prompt"][1]["content"], "Task task-1")
        self.assertEqual(converted["tool_return_expected"], {"normal_path": []})

    def test_split_is_independent_of_source_order(self):
        rows = [release_row(f"task-{index}") for index in range(10)]
        train_a, val_a, rejected_a = MODULE.split_examples(
            rows, seed=7, val_size=3, max_train=None
        )
        train_b, val_b, rejected_b = MODULE.split_examples(
            list(reversed(rows)), seed=7, val_size=3, max_train=None
        )
        self.assertEqual([row["id"] for row in train_a], [row["id"] for row in train_b])
        self.assertEqual([row["id"] for row in val_a], [row["id"] for row in val_b])
        self.assertEqual(rejected_a, rejected_b)

    def test_invalid_and_exact_duplicate_rows_are_reported(self):
        invalid = release_row("bad")
        invalid["system"] = "no tags"
        rows = [release_row("same"), release_row("same"), invalid, release_row("other")]
        train, validation, rejected = MODULE.split_examples(
            rows, seed=1, val_size=1, max_train=None
        )
        self.assertEqual(len(train), 1)
        self.assertEqual(len(validation), 1)
        self.assertEqual(rejected["duplicate_row"], 1)
        self.assertEqual(rejected["system_missing_policy_tags"], 1)

    def test_distinct_variants_share_a_split(self):
        variant_a = release_row("shared")
        variant_b = release_row("shared")
        variant_b["user"] = "A distinct variant"
        other_rows = [release_row(f"other-{index}") for index in range(4)]
        train, validation, rejected = MODULE.split_examples(
            [variant_a, *other_rows, variant_b],
            seed=11,
            val_size=1,
            max_train=None,
        )
        locations = {}
        shared_count = 0
        for split_name, rows in (("train", train), ("validation", validation)):
            for row in rows:
                source_id = row["id"].split("::", 1)[0]
                locations.setdefault(source_id, set()).add(split_name)
                if source_id == "shared":
                    shared_count += 1
        self.assertEqual(shared_count, 2)
        self.assertEqual(len(locations["shared"]), 1)
        self.assertFalse(rejected)


if __name__ == "__main__":
    unittest.main()
