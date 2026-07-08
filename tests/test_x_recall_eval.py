from __future__ import annotations

import unittest
from pathlib import Path

from scripts.evaluate_x_recall import (
    ImageExample,
    compute_metrics,
    examples_from_coco,
    partition_examples,
    positive_image_ids,
    predicts_x,
    select_examples,
    x_category_ids,
)


def synthetic_coco() -> dict:
    return {
        "categories": [
            {"id": 1, "name": "hand_X"},
            {"id": 2, "name": "handwriting"},
            {"id": 3, "name": "hand_circleX"},
            {"id": 4, "name": "hand_X"},
        ],
        "images": [
            {"id": 10, "file_name": "receipt-a.jpg"},
            {"id": 20, "file_name": "receipt-b.jpg"},
            {"id": 30, "file_name": "receipt-c.jpg"},
            {"id": 40, "file_name": "receipt-d.jpg"},
        ],
        "annotations": [
            {"id": 100, "image_id": 10, "category_id": 1},
            {"id": 101, "image_id": 20, "category_id": 2},
            {"id": 102, "image_id": 30, "category_id": 4},
        ],
    }


class XRecallEvalTest(unittest.TestCase):
    def test_x_category_ids_are_looked_up_by_name(self) -> None:
        self.assertEqual(x_category_ids(synthetic_coco()), {1, 3, 4})
        self.assertEqual(positive_image_ids(synthetic_coco()), {10, 30})

    def test_examples_partition_positive_and_negative_images(self) -> None:
        examples = examples_from_coco(
            "train",
            data_dir=Path("/dataset"),
            coco=synthetic_coco(),
            check_files=False,
        )

        positives, negatives = partition_examples(examples)

        self.assertEqual([example.file_name for example in positives], ["receipt-a.jpg", "receipt-c.jpg"])
        self.assertEqual([example.file_name for example in negatives], ["receipt-b.jpg", "receipt-d.jpg"])

    def test_negative_sampling_is_deterministic_for_fixed_seed(self) -> None:
        examples = [
            ImageExample("train", "positive-a.jpg", Path("positive-a.jpg"), True),
            ImageExample("train", "positive-b.jpg", Path("positive-b.jpg"), True),
            ImageExample("test", "negative-a.jpg", Path("negative-a.jpg"), False),
            ImageExample("test", "negative-b.jpg", Path("negative-b.jpg"), False),
            ImageExample("test", "negative-c.jpg", Path("negative-c.jpg"), False),
            ImageExample("test", "negative-d.jpg", Path("negative-d.jpg"), False),
        ]

        first = select_examples(examples, negatives=2, seed=11)
        second = select_examples(examples, negatives=2, seed=11)
        different_seed = select_examples(examples, negatives=2, seed=12)

        self.assertEqual(first, second)
        self.assertNotEqual(
            [example.file_name for example in first if not example.ground_truth],
            [example.file_name for example in different_seed if not example.ground_truth],
        )

    def test_predictions_require_true_not_false_or_null(self) -> None:
        self.assertTrue(predicts_x({"handwritten_x_present": True}))
        self.assertFalse(predicts_x({"handwritten_x_present": False}))
        self.assertFalse(predicts_x({"handwritten_x_present": None}))
        self.assertFalse(predicts_x({}))

    def test_metrics_track_flaky_repeats_and_null_distribution(self) -> None:
        records = [
            record("pos-a.jpg", True, True, 0),
            record("pos-a.jpg", True, True, 1),
            record("pos-a.jpg", True, None, 2),
            record("pos-b.jpg", True, False, 0),
            record("pos-b.jpg", True, None, 1),
            record("pos-b.jpg", True, False, 2),
            record("neg-a.jpg", False, True, 0),
            record("neg-a.jpg", False, False, 1),
            record("neg-a.jpg", False, None, 2),
        ]

        summary = compute_metrics(records)

        self.assertAlmostEqual(summary["repeat_level"]["recall"], 2 / 6)
        self.assertAlmostEqual(summary["repeat_level"]["false_positive_rate"], 1 / 3)
        self.assertAlmostEqual(summary["repeat_level"]["precision"], 2 / 3)
        self.assertAlmostEqual(summary["image_level"]["any_repeat_recall"], 1 / 2)
        self.assertAlmostEqual(summary["image_level"]["majority_repeat_recall"], 1 / 2)
        self.assertEqual(summary["null_distribution"]["positive"], {"true": 2, "false": 2, "null": 2, "other": 0})
        self.assertEqual(summary["null_distribution"]["negative"], {"true": 1, "false": 1, "null": 1, "other": 0})

        pos_a = next(row for row in summary["per_image"] if row["file"] == "pos-a.jpg")
        self.assertEqual(pos_a["detected"], 2)
        self.assertEqual(pos_a["repeats"], 3)
        self.assertEqual(pos_a["flag_values"], ["true", "true", "null"])
        self.assertTrue(pos_a["flaky"])


def record(file_name: str, ground_truth: bool, flag_value: bool | None, repeat_index: int) -> dict:
    return {
        "file": file_name,
        "split": "test",
        "ground_truth": ground_truth,
        "flag_value": flag_value,
        "predicted": flag_value is True,
        "repeat_index": repeat_index,
        "extraction_path": f"extraction/{Path(file_name).stem}.json",
    }


if __name__ == "__main__":
    unittest.main()
